"""Metrics that compare two hands (e.g. a hand and its conversion to another model).

All lengths are in metres and image measurements are in pixels. The first hand is the
reference ("source"), the second one is compared with it ("target").
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from hand2hand.conversion.base import Adapter
from hand2hand.conversion.fit import match_surface, vertex_normals


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


@dataclass
class Camera:
    """Pinhole camera (x right, y down, z forward), without distortion.

    Attributes:
        focal: Focal length in pixels, or ``(fx, fy)``.
        size: Image ``(width, height)`` in pixels.
        principal: Principal point ``(cx, cy)``; the image centre by default.
        rotation, translation: World to camera: ``x_cam = rotation @ x_world + translation``.
    """

    focal: float | tuple[float, float] = 600.0
    size: tuple[int, int] = (640, 480)
    principal: tuple[float, float] | None = None
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))

    @classmethod
    def look_at(cls, eye: Any, target: Any, up: Any = (0.0, 1.0, 0.0), **kwargs: Any) -> Camera:
        """Camera at ``eye`` looking at ``target``, with ``up`` towards the top of the image."""
        eye = np.asarray(eye, dtype=np.float64)
        forward = _unit(np.asarray(target, dtype=np.float64) - eye)
        right = _unit(np.cross(forward, np.asarray(up, dtype=np.float64)))
        rotation = np.stack((right, np.cross(forward, right), forward))
        return cls(rotation=rotation, translation=-rotation @ eye, **kwargs)

    @classmethod
    def facing(cls, centre: Any, front: Any, up: Any, distance: float, **kwargs: Any) -> Camera:
        """Camera ``distance`` in front of ``centre`` (along ``front``), looking at it."""
        centre = np.asarray(centre, dtype=np.float64)
        eye = centre + distance * _unit(np.asarray(front, dtype=np.float64))
        return cls.look_at(eye, centre, up, **kwargs)

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(..., 3)`` world points -> ``(..., 2)`` pixels and ``(...)`` depths."""
        cam = np.asarray(points) @ np.asarray(self.rotation).T + np.asarray(self.translation)
        focal = np.broadcast_to(np.asarray(self.focal, dtype=np.float64), (2,))
        principal = self.principal or (self.size[0] / 2.0, self.size[1] / 2.0)
        depth = cam[..., 2]
        return cam[..., :2] / depth[..., None] * focal + np.asarray(principal), depth


@dataclass
class Evaluation:
    """Per-frame metrics, each ``(B,)`` unless noted. Metres, pixels or ratios.

    Joints (the keypoints that both models have; ``keypoint_names``):
        mpjpe: Mean distance between corresponding keypoints.
        mpjpe_root_aligned: The same after moving the first keypoints (the wrist of a
            hand, the pelvis of a body) to the origin.
        mpjpe_procrustes: The same after the best similarity alignment (PA-MPJPE).
        max_joint_error: Largest keypoint distance.
        joint_errors: ``(B, K)`` distance per keypoint.
    Surface (NaN, like the volume and the silhouette, when a model has no surface):
        surface_distance: Mean distance between the surfaces (both directions).
        surface_p95: 95th percentile of that distance.
        thickness_bias: Mean signed distance; positive when the target is outside the
            source (thicker).
    Volume (voxels; hands are both cut at the source wrist, across the hand's long axis):
        volume_source, volume_target: Volumes in cubic metres.
        volume_iou: Intersection over union of the two volumes.
    Projection (``camera``; by default one facing the source in each frame):
        reprojection_error: Mean distance between the projected keypoints, in pixels.
        reprojection_max: Largest such distance.
        silhouette_iou: Intersection over union of the two silhouettes.
    """

    mpjpe: np.ndarray
    mpjpe_root_aligned: np.ndarray
    mpjpe_procrustes: np.ndarray
    max_joint_error: np.ndarray
    joint_errors: np.ndarray
    surface_distance: np.ndarray
    surface_p95: np.ndarray
    thickness_bias: np.ndarray
    volume_source: np.ndarray
    volume_target: np.ndarray
    volume_iou: np.ndarray
    reprojection_error: np.ndarray
    reprojection_max: np.ndarray
    silhouette_iou: np.ndarray
    keypoint_names: tuple[str, ...] = ()

    def summary(self) -> dict[str, float]:
        """Mean over the frames of every per-frame metric."""
        return {
            f.name: float(np.mean(getattr(self, f.name)))
            for f in fields(self)
            if f.name not in ("joint_errors", "keypoint_names")
        }

    def __str__(self) -> str:
        s = self.summary()
        mm = lambda v: f"{v * 1e3:7.2f} mm"  # noqa: E731
        ml = lambda v: f"{v * 1e6:7.1f} ml"  # noqa: E731
        rows = [
            ("MPJPE", mm(s["mpjpe"])),
            ("MPJPE (root-aligned)", mm(s["mpjpe_root_aligned"])),
            ("MPJPE (Procrustes)", mm(s["mpjpe_procrustes"])),
            ("Max joint error", mm(s["max_joint_error"])),
            ("Surface distance", mm(s["surface_distance"])),
            ("Surface distance (95%)", mm(s["surface_p95"])),
            ("Thickness bias", mm(s["thickness_bias"])),
            ("Volume (source)", ml(s["volume_source"])),
            ("Volume (target)", ml(s["volume_target"])),
            ("Volume IoU", f"{s['volume_iou']:7.3f}"),
            ("Reprojection error", f"{s['reprojection_error']:7.2f} px"),
            ("Reprojection max", f"{s['reprojection_max']:7.2f} px"),
            ("Silhouette IoU", f"{s['silhouette_iou']:7.3f}"),
        ]
        return "\n".join(f"{name:<24}{value}" for name, value in rows)


def common_keypoints(source: Adapter, target: Adapter) -> tuple[list[int], list[int], tuple]:
    """Indices into the keypoints of each adapter of those that both have, and their names."""
    names = tuple(n for n in source.keypoint_names if n in target.keypoint_names)
    if len(names) < 3:
        raise ValueError(f"{source.model_name} and {target.model_name} share too few keypoints")
    return (
        [source.keypoint_names.index(n) for n in names],
        [target.keypoint_names.index(n) for n in names],
        names,
    )


def evaluate_adapters(
    source: Adapter,
    sx: dict,
    target: Adapter,
    tx: dict,
    *,
    camera: Camera | None = None,
    voxel: float | None = None,
) -> Evaluation:
    """Compare two parts given as adapters and their parameter dicts (same batch size)."""
    index_s, index_t, names = common_keypoints(source, target)
    all_s = source.keypoints(sx)
    kp_s, kp_t = all_s[:, index_s], target.keypoints(tx)[:, index_t]
    errors = np.linalg.norm(kp_t - kp_s, axis=-1)
    rooted = np.linalg.norm((kp_t - kp_t[:, :1]) - (kp_s - kp_s[:, :1]), axis=-1).mean(axis=1)
    # Without a surface on both sides (a model of the bones has none), the metrics of
    # the surface, the volume and the silhouette are NaN.
    surfaces = source.has_surface and target.has_surface
    if surfaces:
        verts_s, verts_t = source.surface_vertices(sx), target.surface_vertices(tx)
        faces_s, faces_t = source.surface_faces, target.surface_faces
    voxel = voxel or source.voxel
    tolerance = max(source.surface_tolerance, target.surface_tolerance)

    batch = kp_s.shape[0]
    out = {
        name: np.full(batch, np.nan)
        for name in (
            "mpjpe_procrustes", "surface_distance", "surface_p95", "thickness_bias",
            "volume_source", "volume_target", "volume_iou",
            "reprojection_error", "reprojection_max", "silhouette_iou",
        )
    }  # fmt: skip
    for b in range(batch):
        out["mpjpe_procrustes"][b] = np.linalg.norm(
            _similarity_align(kp_t[b], kp_s[b]) - kp_s[b], axis=-1
        ).mean()
        if surfaces:
            signed = _signed_surface_distances(verts_s[b], faces_s, verts_t[b], faces_t, tolerance)
            out["surface_distance"][b] = np.abs(signed).mean()
            out["surface_p95"][b] = np.percentile(np.abs(signed), 95)
            out["thickness_bias"][b] = signed.mean()

            vol_s, vol_t, iou = _volumes(
                verts_s[b], faces_s, verts_t[b], faces_t, voxel, source.clip_plane(all_s[b])
            )
            out["volume_source"][b], out["volume_target"][b] = vol_s, vol_t
            out["volume_iou"][b] = iou

        cam = camera or Camera.facing(*source.view_frame(all_s[b]), source.camera_distance)
        uv_s, _ = cam.project(kp_s[b])
        uv_t, _ = cam.project(kp_t[b])
        pixel = np.linalg.norm(uv_t - uv_s, axis=-1)
        out["reprojection_error"][b], out["reprojection_max"][b] = pixel.mean(), pixel.max()
        if surfaces:
            out["silhouette_iou"][b] = _silhouette_iou(
                cam, verts_s[b], faces_s, verts_t[b], faces_t
            )

    return Evaluation(
        mpjpe=errors.mean(axis=1),
        mpjpe_root_aligned=rooted,
        max_joint_error=errors.max(axis=1),
        joint_errors=errors,
        keypoint_names=names,
        **out,
    )


# --- joints --------------------------------------------------------------------------------


def _similarity_align(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """``points`` after the similarity transform that best matches ``reference`` (Umeyama)."""
    mu_p, mu_r = points.mean(axis=0), reference.mean(axis=0)
    p, r = points - mu_p, reference - mu_r
    u, s, vt = np.linalg.svd(r.T @ p)
    sign = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = (u * sign) @ vt
    scale = (s * sign).sum() / (p**2).sum()
    return scale * p @ rotation.T + mu_r


# --- surface -------------------------------------------------------------------------------


def _signed_surface_distances(
    verts_s: np.ndarray,
    faces_s: np.ndarray,
    verts_t: np.ndarray,
    faces_t: np.ndarray,
    tolerance: float = 0.015,
) -> np.ndarray:
    """Point-to-plane distances in both directions; positive where the target is outside."""
    normals_s, normals_t = vertex_normals(verts_s, faces_s), vertex_normals(verts_t, faces_t)
    kept, index, normals = match_surface(
        verts_s, normals_s, verts_t, faces_t, max_distance=tolerance
    )
    source_inside = np.einsum("ij,ij->i", verts_t[index] - verts_s[kept], normals)
    kept, index, normals = match_surface(
        verts_t, normals_t, verts_s, faces_s, max_distance=tolerance
    )
    target_outside = np.einsum("ij,ij->i", verts_t[kept] - verts_s[index], normals)
    signed = np.concatenate((source_inside, target_outside))
    return signed if signed.size else np.full(1, np.nan)


# --- rasterisation shared by the volume and the silhouette ------------------------------------


def _rasterize(triangles: np.ndarray, shape: tuple[int, int]):
    """Cells of a grid whose centres lie inside 2D triangles.

    Args:
        triangles: ``(F, 3, 2)`` in grid coordinates (cell ``(i, j)`` has its centre at
            ``(i + 0.5, j + 0.5)``).
        shape: Number of cells along the two axes.

    Yields:
        ``(face, i (k,), j (k,), barycentric (k, 3))`` for every triangle that covers cells.
    """
    lo = np.maximum(np.ceil(triangles.min(axis=1) - 0.5), 0).astype(np.int64)
    hi = np.minimum(np.floor(triangles.max(axis=1) - 0.5), np.array(shape) - 1).astype(np.int64)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    for f in np.nonzero((hi >= lo).all(axis=1) & (np.abs(area) > 1e-12))[0]:
        i, j = np.meshgrid(
            np.arange(lo[f, 0], hi[f, 0] + 1), np.arange(lo[f, 1], hi[f, 1] + 1), indexing="ij"
        )
        x, y = i.ravel() + 0.5, j.ravel() + 0.5
        w0 = ((b[f, 0] - x) * (c[f, 1] - y) - (b[f, 1] - y) * (c[f, 0] - x)) / area[f]
        w1 = ((c[f, 0] - x) * (a[f, 1] - y) - (c[f, 1] - y) * (a[f, 0] - x)) / area[f]
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if inside.any():
            yield (
                f,
                i.ravel()[inside],
                j.ravel()[inside],
                np.stack((w0, w1, w2), axis=1)[inside],
            )


# --- volume --------------------------------------------------------------------------------


def _close_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Close every hole (e.g. the wrist) with a fan of triangles around its centre."""
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    unique, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    open_edges = unique[counts == 1]
    if len(open_edges) == 0:
        return vertices, faces
    n = len(vertices)
    graph = coo_matrix((np.ones(len(open_edges)), (open_edges[:, 0], open_edges[:, 1])), (n, n))
    _, labels = connected_components(graph, directed=False)
    centres, caps = [], []
    for label in np.unique(labels[open_edges[:, 0]]):
        loop = open_edges[labels[open_edges[:, 0]] == label]
        centres.append(vertices[np.unique(loop)].mean(axis=0))
        caps.append(np.column_stack((loop, np.full(len(loop), n + len(centres) - 1))))
    return np.vstack((vertices, centres)), np.vstack((faces, *caps))


def _voxelize(
    vertices: np.ndarray, faces: np.ndarray, origin: np.ndarray, voxel: float, shape: tuple
) -> np.ndarray:
    """Occupancy ``shape`` of a closed mesh: voxel centres inside it (ray parity along z)."""
    vertices, faces = _close_mesh(vertices, faces)
    grid = (vertices - origin) / voxel
    tri = grid[faces]
    columns, heights = [], []
    for f, i, j, weights in _rasterize(tri[..., :2], shape[:2]):
        columns.append(i * shape[1] + j)
        heights.append(weights @ tri[f, :, 2])
    occupancy = np.zeros((shape[0] * shape[1], shape[2] + 1), dtype=np.int32)
    if columns:
        columns, heights = np.concatenate(columns), np.concatenate(heights)
        order = np.lexsort((heights, columns))
        columns, heights = columns[order], heights[order]
        # Crossings 0-1, 2-3, ... of each column bound the inside of the mesh.
        start = np.r_[0, np.nonzero(np.diff(columns))[0] + 1]
        rank = np.arange(len(columns)) - np.repeat(start, np.diff(np.r_[start, len(columns)]))
        enter = np.nonzero((rank % 2 == 0)[:-1] & (columns[:-1] == columns[1:]))[0]
        first = np.clip(np.ceil(heights[enter] - 0.5), 0, shape[2]).astype(np.int64)
        last = np.clip(np.floor(heights[enter + 1] - 0.5) + 1, 0, shape[2]).astype(np.int64)
        valid = last > first
        np.add.at(occupancy, (columns[enter][valid], first[valid]), 1)
        np.add.at(occupancy, (columns[enter][valid], last[valid]), -1)
    return (np.cumsum(occupancy, axis=1)[:, :-1] > 0).reshape(shape)


def _volumes(
    verts_s: np.ndarray,
    faces_s: np.ndarray,
    verts_t: np.ndarray,
    faces_t: np.ndarray,
    voxel: float,
    plane: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[float, float, float]:
    """Volumes of the two meshes and their IoU.

    With ``plane = (point, direction)`` only the voxels beyond that plane are counted
    (hand models cut the forearm off at different places).
    """
    both = np.vstack((verts_s, verts_t))
    # Offset by an irrational fraction of a voxel, so that no ray runs along an edge.
    origin = both.min(axis=0) - voxel * (1.0 + np.array([0.137, 0.271, 0.419]))
    shape = tuple(np.ceil((both.max(axis=0) - origin) / voxel).astype(int) + 1)
    centres = np.stack(
        np.meshgrid(*(origin[k] + (np.arange(shape[k]) + 0.5) * voxel for k in range(3)),
                    indexing="ij"),
        axis=-1,
    )  # fmt: skip
    beyond = True if plane is None else (centres - plane[0]) @ _unit(plane[1]) >= 0.0
    occ_s = _voxelize(verts_s, faces_s, origin, voxel, shape) & beyond
    occ_t = _voxelize(verts_t, faces_t, origin, voxel, shape) & beyond
    union = np.count_nonzero(occ_s | occ_t)
    iou = np.count_nonzero(occ_s & occ_t) / union if union else np.nan
    return occ_s.sum() * voxel**3, occ_t.sum() * voxel**3, iou


# --- projection ----------------------------------------------------------------------------


def _silhouette(camera: Camera, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray | None:
    """``(width, height)`` mask of the projected mesh; None if it reaches behind the camera."""
    pixels, depth = camera.project(vertices)
    if (depth <= 1e-6).any():
        return None
    mask = np.zeros(camera.size, dtype=bool)
    for _, i, j, _ in _rasterize(pixels[faces], camera.size):
        mask[i, j] = True
    return mask


def _silhouette_iou(
    camera: Camera, verts_s: np.ndarray, faces_s: np.ndarray, verts_t: np.ndarray, faces_t
) -> float:
    mask_s, mask_t = _silhouette(camera, verts_s, faces_s), _silhouette(camera, verts_t, faces_t)
    if mask_s is None or mask_t is None:
        return float("nan")
    union = np.count_nonzero(mask_s | mask_t)
    return np.count_nonzero(mask_s & mask_t) / union if union else float("nan")
