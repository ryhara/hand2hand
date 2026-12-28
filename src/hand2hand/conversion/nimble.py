"""NIMBLE hand adapter for conversion.

The keypoints are the 21 joints that the model regresses from its skin, which are placed
as those of MANO (the model's own joints sit on its bones, several millimetres away).
The surface is the outside of the skin: the skin vertices that no triangle uses lie
inside the hand and are left out. The pose is the axis-angle pose of the 19 finger
joints relative to the template, and the shape is in standard deviations.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np
import scipy.sparse
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from hand2hand.conversion.base import (
    Adapter,
    HandAdapter,
    ParamGroup,
    Params,
    Penalty,
    rotations_to_axis_angle,
)
from hand2hand.conversion.fit import boundary_vertices, vertex_normals
from hand2hand.geometry import axis_angle_to_matrix, check_pose_format
from hand2hand.models.nimble import (
    BONE_JOINTS,
    MANO_JOINT_NAMES,
    NIMBLE,
    NUM_BETAS,
    NUM_BONES,
    NUM_HAND_POSE,
)

#: The skin is matched to the surface of MANO where it stays this close to it (metres;
#: the wrist of NIMBLE goes on beyond that of MANO) and faces the same way.
MANO_MAX_DISTANCE = 3e-3
MANO_MIN_NORMAL_DOT = 0.5
_NEIGHBOURS = 8  # nearest vertices of MANO whose triangles are tried for each skin vertex
_TRIAL_POSES = 6  # poses in which a skin vertex has to stay with its triangle
_TRIAL_ANGLE = 0.35  # their standard deviation, radians per axis


def closest_on_triangles(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Barycentric coordinates ``(..., 3)`` of the point of each triangle ``(..., 3, 3)``
    that is closest to the point ``(..., 3)`` given with it."""
    a, b, c = triangles[..., 0, :], triangles[..., 1, :], triangles[..., 2, :]
    ab, ac, ap = b - a, c - a, points - a
    dot = lambda x, y: np.einsum("...i,...i->...", x, y)  # noqa: E731
    d00, d01, d11 = dot(ab, ab), dot(ab, ac), dot(ac, ac)
    d20, d21 = dot(ap, ab), dot(ap, ac)
    denom = np.maximum(d00 * d11 - d01 * d01, 1e-30)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    best = np.stack([1.0 - v - w, v, w], axis=-1)
    inside = (best >= 0).all(axis=-1)
    # Outside the triangle, the closest point is on one of its edges.
    distance = np.where(inside, 0.0, np.inf)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p, q = triangles[..., i, :], triangles[..., j, :]
        edge = q - p
        t = np.clip(dot(points - p, edge) / np.maximum(dot(edge, edge), 1e-30), 0.0, 1.0)
        d = np.linalg.norm(points - (p + t[..., None] * edge), axis=-1)
        on_edge = np.zeros_like(best)
        on_edge[..., i], on_edge[..., j] = 1.0 - t, t
        closer = d < distance
        best = np.where(closer[..., None], on_edge, best)
        distance = np.where(closer, d, distance)
    return best


#: Weight of the prior on the twist of each finger joint about its bone (see the MANO
#: adapter): the keypoints barely depend on it.
TWIST_PRIOR = 0.02

#: Number of vertices of the MANO mesh, which the model can express its skin in.
_MANO_VERTICES = 778


def _rows(x: Any, size: int) -> np.ndarray:
    if x is None:
        return np.zeros((1, size))
    x = np.asarray(x, dtype=np.float64)
    x = x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])
    if x.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {x.shape[1]}")
    return np.pad(x, ((0, 0), (0, size - x.shape[1])))


class NimbleHand(HandAdapter):
    model_name = "nimble"
    keypoint_names = MANO_JOINT_NAMES
    groups = (
        ParamGroup("global_orient", 3, "global", axis_angle=True),
        ParamGroup("transl", 3, "global"),
        ParamGroup("hand_pose", NUM_HAND_POSE, "pose", prior=1e-3, axis_angle=True),
        ParamGroup("betas", NUM_BETAS, "shape", prior=1e-3, prior_keypoints=1e-2),
    )

    def __init__(self, model: NIMBLE, side: str | None = None) -> None:
        if side is not None and side != model.side:
            raise ValueError(f"The NIMBLE model is a {model.side} hand, but side={side!r}")
        self.model = model
        self.side = model.side
        twist = {"twist": Penalty(TWIST_PRIOR, self._twist_penalty(model))}
        self.groups = tuple(
            replace(g, penalties=twist) if g.name == "hand_pose" else g for g in self.groups
        )
        # The outside of the skin: the vertices that its triangles use, renumbered.
        start = model.vertex_ranges["skin"][0]
        faces = model.mesh_faces["skin"]
        used = np.unique(faces)
        renumber = np.full(model.num_vertices, -1, dtype=np.int64)
        renumber[used] = np.arange(used.size)
        self._surface_ids = used + start  # among all vertices of the model
        self._renumber = renumber
        self._faces = renumber[faces]
        self._from_mano: dict = {}  # correspondences from the surface of MANO, by its faces

    @staticmethod
    def _twist_penalty(model: NIMBLE) -> np.ndarray:
        """``(19, 57)``: for each finger joint, the part of its axis-angle rotation that is
        about its own bone (towards the next joint), in the template."""
        joints = np.asarray(model.joint_template)
        if model.side == "left":  # the pose is that of the right hand
            joints = joints * np.array([-1.0, 1.0, 1.0])
        penalty = np.zeros((NUM_BONES - 1, NUM_HAND_POSE))
        for k, j in enumerate(BONE_JOINTS[1:]):
            bone = joints[j + 1] - joints[j]
            penalty[k, 3 * k : 3 * k + 3] = bone / np.linalg.norm(bone)
        return penalty

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None) -> NIMBLE:
        return NIMBLE(side=side, model_dir=model_dir)

    def from_model_params(
        self,
        betas: Any = None,
        hand_pose: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        *,
        use_pca: bool = False,
        flat_hand_mean: bool = False,
        normalized: bool = True,
        mesh: str = "skin",  # only changes the vertices that the model returns
        mano_joints: bool = False,  # only changes the joints that the model returns
        handle_collision: bool = False,  # a correction of the skin that the fit leaves out
        pose_format: str = "axis_angle",
    ) -> Params:
        model = self.model
        if check_pose_format(pose_format):
            # As in the model: rotations are full poses, without the mean pose.
            if use_pca:
                raise ValueError("use_pca needs axis-angle poses (pose_format='axis_angle')")
            if hand_pose is not None:
                hand_pose = rotations_to_axis_angle(hand_pose, NUM_BONES - 1, pose_format)
            if global_orient is not None:
                global_orient = rotations_to_axis_angle(global_orient, 1, pose_format)
            flat_hand_mean = True
        if use_pca:
            pose = _rows(hand_pose, NUM_HAND_POSE)
            if hand_pose is not None:
                pose = model.pose_from_pca(pose[:, : np.shape(hand_pose)[-1]], normalized)
        else:
            pose = _rows(hand_pose, NUM_HAND_POSE)
            if hand_pose is not None and np.shape(hand_pose)[-1] != NUM_HAND_POSE:
                raise ValueError(f"hand_pose must have {NUM_HAND_POSE} values when use_pca=False")
        if not flat_hand_mean:
            pose = pose + model.pose_mean
        shape = _rows(betas, NUM_BETAS)
        if not normalized:  # the fit works in standard deviations
            shape = (shape - model.shape_mean) / model.shape_std
        x = {
            "global_orient": _rows(global_orient, 3),
            "transl": _rows(transl, 3),
            "hand_pose": np.asarray(pose, dtype=np.float64),
            "betas": shape,
        }
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        return {g.name: np.array(x[g.name]) for g in self.groups} | {"flat_hand_mean": True}

    def _pose(self, x: Params):
        """What the vertices depend on: shape coefficients, pose feature and transforms."""
        model = self.model
        shape = model.shape_coefficients(x["betas"])
        batch = shape.shape[0]
        global_rot = axis_angle_to_matrix(x["global_orient"])[:, None]
        finger_rot = axis_angle_to_matrix(x["hand_pose"].reshape(batch, NUM_BONES - 1, 3))
        _, transforms, feature = model.skeleton(shape, global_rot, finger_rot)
        return shape, feature, transforms

    def keypoints(self, x: Params) -> np.ndarray:
        """The same joints as ``model.forward(..., mano_joints=True)``."""
        return self.model.mano_joints(*self._pose(x)) + x["transl"][:, None]

    @property
    def surface_faces(self) -> np.ndarray:
        return self._faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        ids = self._surface_ids if index is None else self._surface_ids[np.asarray(index)]
        return self.model.skinned(ids, *self._pose(x)) + x["transl"][:, None]

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient rotates about the carpal joint, which depends on the shape.
        model = self.model
        shape = np.asarray(x["betas"]) * np.asarray(model.shape_std) + np.asarray(model.shape_mean)
        root = np.asarray(model.joint_template)[0] + shape @ np.asarray(model.joint_shapedirs)[0].T
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, root + x["transl"]) + translation - root
        return out

    def vertex_correspondence(self, source: Adapter):
        """The surface of MANO in the topology of the skin.

        The model's file only gives the other direction (:meth:`correspondence_to`), so
        this one is derived from it: the skin of the template in the topology of MANO is
        a mesh that lies on the skin, and each skin vertex is placed on a triangle of it
        nearby: the one that it stays closest to when the hand is posed (the closest one
        in the template may belong to the next finger). Vertices that have no place on
        it (the wrist beyond the end of MANO, mostly) are left out.
        """
        forward = self.correspondence_to(source)
        if forward is None:
            return None
        faces = np.asarray(source.surface_faces)
        key = faces.tobytes()
        if key not in self._from_mano:
            self._from_mano[key] = self._place_on_mano(forward[0], faces)
        return self._from_mano[key]

    def _place_on_mano(self, to_mano, faces: np.ndarray):
        skin = np.asarray(self.model.v_template, dtype=np.float64)[self._surface_ids]
        mano = to_mano @ skin  # the template skin, as a mesh with the topology of MANO
        tree = cKDTree(mano)
        _, near = tree.query(skin, k=min(_NEIGHBOURS, len(mano)))
        near = near.reshape(len(skin), -1)
        # The triangles around the nearest vertices of each skin vertex.
        incident = scipy.sparse.csr_matrix(
            (np.ones(faces.size, dtype=bool), (faces.ravel(), np.repeat(np.arange(len(faces)), 3))),
            shape=(len(mano), len(faces)),
        )
        candidates = incident[near.ravel()].tocoo()
        rows, tris = candidates.row // near.shape[1], candidates.col
        pairs = np.unique(np.stack([rows, tris], axis=1), axis=0)
        rows, tris = pairs[:, 0], pairs[:, 1]

        bary = closest_on_triangles(skin[rows], mano[faces[tris]])
        corner = mano[faces[tris]]
        normal = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
        facing = np.einsum("nc,nc->n", normal, vertex_normals(skin, self._faces)[rows])
        # A point on the open edge of MANO is where its surface ends, not a place on it.
        edge = boundary_vertices(faces, len(mano))[faces[tris]]
        on_edge = ((bary > 1e-9) <= edge).all(axis=1)

        # How far the vertex gets from its place on the triangle, over some poses.
        rng = np.random.default_rng(0)
        pose = np.concatenate(
            [
                np.zeros((1, NUM_HAND_POSE)),
                rng.normal(size=(_TRIAL_POSES, NUM_HAND_POSE)) * _TRIAL_ANGLE,
            ]
        )
        posed = np.asarray(self.surface_vertices(self.from_model_params(hand_pose=pose)))
        distance = np.zeros(len(rows))
        for vertices in posed:
            place = np.einsum("nk,nkc->nc", bary, (to_mano @ vertices)[faces[tris]])
            distance = np.maximum(distance, np.linalg.norm(vertices[rows] - place, axis=1))
        distance = np.where((facing > MANO_MIN_NORMAL_DOT) & ~on_edge, distance, np.inf)

        # The best of the candidates of each skin vertex.
        order = np.lexsort((distance, rows))
        first = order[np.concatenate([[True], rows[order][1:] != rows[order][:-1]])]
        first = first[distance[first] < MANO_MAX_DISTANCE]
        index = rows[first]
        matrix = scipy.sparse.csr_matrix(
            (bary[first].ravel(), (np.repeat(index, 3), faces[tris[first]].ravel())),
            shape=(len(skin), len(mano)),
        )
        return matrix, index

    def correspondence_to(self, target: Adapter):
        """The skin in the topology of MANO, from the model's own file (if it is there)."""
        model = self.model
        if (
            target.part != "hand"
            or target.model_name != "mano"
            or model.mano_vertex_ids is None
            or target.model.num_vertices != _MANO_VERTICES
            or model.mano_vertex_ids.shape[0] != _MANO_VERTICES
        ):
            return None
        ids = self._renumber[model.mano_vertex_ids]
        if ids.min() < 0:
            return None
        rows = np.repeat(np.arange(ids.shape[0]), ids.shape[1])
        matrix = scipy.sparse.csr_matrix(
            (np.asarray(model.mano_vertex_weights).ravel(), (rows, ids.ravel())),
            shape=(ids.shape[0], self._surface_ids.size),
        )
        return matrix, np.arange(ids.shape[0])
