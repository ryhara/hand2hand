"""Rotation and skinning utilities (batched; NumPy or torch, see ``hand2hand.backend``)."""

from __future__ import annotations

import numpy as np

from hand2hand.backend import backend_of


def _skew(xp, v):
    """Cross-product matrices of ``v``: ``(..., 3) -> (..., 3, 3)``."""
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zeros = x * 0.0
    rows = xp.stack([zeros, -z, y, z, zeros, -x, -y, x, zeros], axis=-1)
    return rows.reshape(*v.shape[:-1], 3, 3)


def axis_angle_to_matrix(axis_angle):
    """Rodrigues' formula. ``(..., 3) -> (..., 3, 3)``.

    Differentiable everywhere, including at the zero rotation.
    """
    xp = backend_of(axis_angle)
    aa = xp.asarray(axis_angle)
    squared = xp.sum(aa * aa, axis=-1, keepdims=True)
    # Below this angle (1e-12) the rotation is the identity plus the first-order term. The
    # square root is never taken at zero, where its derivative is infinite.
    small = squared < 1e-24
    angle = xp.sqrt(xp.where(small, 1.0, squared))
    k = _skew(xp, aa / angle)
    eye = xp.eye(3, like=aa)
    rot = eye + xp.sin(angle)[..., None] * k + (1.0 - xp.cos(angle))[..., None] * (k @ k)
    return xp.where(small[..., None], eye + _skew(xp, aa), rot)


POSE_FORMATS = ("axis_angle", "matrix", "rot6d")


def check_pose_format(pose_format: str) -> bool:
    """Whether poses are given as rotations (``"matrix"``, ``"rot6d"``) rather than
    axis-angle vectors."""
    if pose_format not in POSE_FORMATS:
        raise ValueError(f"pose_format must be one of {POSE_FORMATS}, got {pose_format!r}")
    return pose_format != "axis_angle"


def rot6d_to_matrix(rot6d):
    """6D rotations (Zhou et al., CVPR 2019) to matrices. ``(..., 6) -> (..., 3, 3)``.

    The six values are the first two columns of the rotation matrix, one after the other
    (``x1, y1, z1, x2, y2, z2``); they need not be orthonormal. Other layouts are in use:
    interleaved columns (``x.reshape(3, 2)``), or the first two rows, which gives the
    transposed rotation.
    """
    xp = backend_of(rot6d)
    x = xp.asarray(rot6d)
    a, b = x[..., :3], x[..., 3:]

    def normalize(v):
        return v / xp.sqrt(xp.sum(v * v, axis=-1, keepdims=True) + 1e-30)

    c0 = normalize(a)
    c1 = normalize(b - xp.sum(c0 * b, axis=-1, keepdims=True) * c0)
    return xp.stack([c0, c1, xp.cross(c0, c1)], axis=-1)


def matrix_to_rot6d(rot):
    """The 6D representation of rotation matrices. ``(..., 3, 3) -> (..., 6)``."""
    xp = backend_of(rot)
    return xp.concatenate([rot[..., :, 0], rot[..., :, 1]], axis=-1)


def as_rotations(x, n_joints: int, name: str, like, pose_format: str = "matrix"):
    """Rotations given by the user as matrices ``(B, n_joints, 3, 3)`` (identity if None).

    ``pose_format="matrix"`` takes ``(B, n_joints, 3, 3)`` (also ``(n_joints, 3, 3)`` and,
    for a single joint, ``(3, 3)`` and ``(B, 3, 3)``); ``"rot6d"`` takes ``(B, n_joints, 6)``
    or ``(B, n_joints * 6)`` (see :func:`rot6d_to_matrix`).
    """
    xp = backend_of(like)
    if x is None:
        return xp.broadcast_to(xp.eye(3, like=like), (1, n_joints, 3, 3))
    x = xp.asarray(x, like=like)
    size = 1
    for n in x.shape:
        size *= int(n)
    if pose_format == "rot6d":
        if size % (n_joints * 6) != 0 or int(x.shape[-1]) not in (6, n_joints * 6):
            raise ValueError(
                f"{name} must be 6D rotations of shape (B, {n_joints}, 6), got {tuple(x.shape)}"
            )
        return rot6d_to_matrix(x.reshape(-1, n_joints, 6))
    if tuple(x.shape[-2:]) != (3, 3) or size % (n_joints * 9) != 0:
        raise ValueError(
            f"{name} must be rotation matrices of shape (B, {n_joints}, 3, 3), got {tuple(x.shape)}"
        )
    return x.reshape(-1, n_joints, 3, 3)


def make_transform(rot, translation):
    """Homogeneous transforms: ``(..., 3, 3)`` and ``(..., 3)`` -> ``(..., 4, 4)``."""
    xp = backend_of(rot, translation)
    top = xp.concatenate([rot, translation[..., None]], axis=-1)
    bottom = xp.eye(4, like=rot)[3:].reshape(*([1] * (rot.ndim - 2)), 1, 4)
    bottom = xp.broadcast_to(bottom, (*rot.shape[:-2], 1, 4))
    return xp.concatenate([top, bottom], axis=-2)


def forward_kinematics(rot, joints, parents: np.ndarray):
    """Compose local rotations along the kinematic tree.

    Args:
        rot: ``(B, J, 3, 3)`` local rotations.
        joints: ``(B, J, 3)`` rest-pose joint locations.
        parents: ``(J,)`` parent indices (``-1`` for the root), topologically sorted.

    Returns:
        ``(posed_joints (B, J, 3), skinning_transforms (B, J, 4, 4))``.
    """
    xp = backend_of(rot, joints)
    root = [max(int(p), 0) for p in parents]
    offsets = xp.concatenate([joints[:, :1], (joints - joints[:, root])[:, 1:]], axis=1)
    local = make_transform(rot, offsets)  # relative to the parent
    world = []
    for j in range(joints.shape[1]):
        p = int(parents[j])
        world.append(local[:, j] if p < 0 else world[p] @ local[:, j])
    world = xp.stack(world, axis=1)
    world_rot, posed_joints = world[..., :3, :3], world[..., :3, 3]
    # Skinning transform: undo the rest pose, then apply the posed one.
    translation = posed_joints - (world_rot @ joints[..., None])[..., 0]
    return posed_joints, make_transform(world_rot, translation)


def linear_blend_skinning(vertices, weights, transforms):
    """``vertices (B, V, 3)``, ``weights (V, J)``, ``transforms (B, J, 4, 4)`` -> ``(B, V, 3)``."""
    xp = backend_of(vertices, transforms)
    blended = xp.einsum("vj,bjik->bvik", weights, transforms)
    return xp.einsum("bvik,bvk->bvi", blended[..., :3, :3], vertices) + blended[..., :3, 3]


def rigid_align(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Best rigid motion between point sets (Kabsch), without reflection.

    Args:
        source, target: ``(B, N, 3)`` corresponding points.

    Returns:
        ``(rotation (B, 3, 3), translation (B, 3))`` minimising
        ``|source @ rotation.T + translation - target|``.
    """
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mu_s, mu_t = source.mean(axis=1), target.mean(axis=1)
    cov = np.einsum("bni,bnj->bij", target - mu_t[:, None], source - mu_s[:, None])
    u, _, vt = np.linalg.svd(cov)
    sign = np.ones((source.shape[0], 3))
    sign[:, 2] = np.sign(np.linalg.det(u @ vt))
    rotation = (u * sign[:, None, :]) @ vt
    return rotation, mu_t - np.einsum("bij,bj->bi", rotation, mu_s)


def nearest_rotation(matrix, iterations: int = 20):
    """The rotation closest to ``(..., 3, 3)`` matrices of positive determinant (the
    orthogonal factor of their polar decomposition, by Newton's iteration)."""
    xp = backend_of(matrix)

    def size(x):
        return xp.sqrt(xp.einsum("...ij,...ij->...", x, x))[..., None, None]

    x = matrix
    for _ in range(iterations):
        a, b, c = x[..., 0, :], x[..., 1, :], x[..., 2, :]
        cofactors = xp.stack([xp.cross(b, c), xp.cross(c, a), xp.cross(a, b)], axis=-2)
        inverse = cofactors / xp.einsum("...i,...i->...", a, cofactors[..., 0, :])[..., None, None]
        scale = xp.sqrt(size(inverse) / size(x))
        x = 0.5 * (scale * x + inverse / scale)
    return x
