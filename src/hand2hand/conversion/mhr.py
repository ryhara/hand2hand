"""MHR adapters for conversion: one hand, or the whole body.

Hand: the hand of the full-body rig is placed with the rig's root; the rest of the body
keeps the pose it was given (the rest pose by default). The fitted parameters are the
finger rotations (pose), the hand and finger scale parameters (shape) and, when the
surface is matched, the identity components of the hands (which do not move the joints).

Body: the fitted parameters are the root (global), the pose parameters of the body and
the fingers and the expression (pose), the scale parameters (shape) and, when the surface
is matched, the identity components.

Between the body and SMPL or SMPL-X, the surfaces are fitted vertex to vertex if the
surface mappings of the MHR repository (``tools/mhr_smpl_conversion/assets``) are found
in the model directory; they are made for the LOD 1 mesh.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import scipy.sparse
from scipy.spatial.transform import Rotation

from hand2hand.backend import backend_of, is_tensor
from hand2hand.conversion.base import (
    BODY_EXTREMITIES,
    FINGERS,
    SIDES,
    Adapter,
    BodyAdapter,
    ParamGroup,
    Params,
    Penalty,
    extremity_vertices,
)
from hand2hand.models.mhr import (
    CM_TO_M,
    MHR,
    NUM_EXPRESSION,
    NUM_IDENTITY,
    NUM_MODEL_PARAMS,
    PARAMS_PER_JOINT,
    _euler_xyz_to_matrix,
    _euler_xyz_to_quat,
    _quat_mul,
    _quat_rotate,
    _state_mul,
)
from hand2hand.paths import resolve_model_dir

_ROOT_JOINT = "root"
_ROOT_PARAMS = ("root_tx", "root_ty", "root_tz", "root_rx", "root_ry", "root_rz")
_HAND_IDENTITY = slice(40, 45)  # identity components of the hands
_SURFACE_WEIGHT = 0.5  # a vertex belongs to the hand if this much of its skinning does


class _MhrPart(Adapter):
    """What the adapters of MHR share.

    Parameter dict: ``base`` (all 204 model parameters) and ``identity`` (all 45), plus
    the groups, which overwrite their entries in those (``_index``: group -> model
    parameters, ``_identity_index``: group -> identity components). The expression is
    passed through as ``expression``.
    """

    model_name = "mhr"
    _index: dict[str, list[int]]
    _identity_index: dict[str, slice]

    def _init_root(self, model: MHR) -> None:
        self.model = model
        self._surface = None  # built on first use
        self._depth = None
        self._plans: dict[Any, tuple] = {}
        # The pose correctives are part of the fit if the model was loaded with them.
        self.pose_correctives = model.correctives is not None
        self._corrective_cache = _Cache(model.correctives)
        if self.pose_correctives:
            features = 6 * (len(model.parents) - 2)
            self._corrective_index = (model._corr_rows, model._corr_cols)
            self._corrective_values = model._corr_weights
            self._corrective_weights = scipy.sparse.csr_matrix(
                (model._corr_weights, self._corrective_index),
                shape=(model._num_hidden, features),
            )
        # apply_rigid assumes that the root joint is a child of a fixed identity joint.
        self._root = model.joint_index(_ROOT_JOINT)
        rows = model.parameter_transform.reshape(-1, PARAMS_PER_JOINT, NUM_MODEL_PARAMS)
        parent = model.parents[self._root]
        if parent >= 0 and (
            model.parents[parent] >= 0
            or np.any(rows[parent])
            or np.any(model.joint_offsets[parent])
            or not np.allclose(np.abs(model.joint_prerotations[parent]), (0, 0, 0, 1))
        ):
            raise NotImplementedError("Unsupported MHR rig: the root joint has a moving parent")
        self._root_rows = rows[self._root, :6]  # (6, 204): translation (cm) and Euler angles
        # Parameters that are angles and nothing else: each turns one or more joints about
        # an axis, all by the same amount, so a whole turn more is the same pose.
        size = np.abs(rows).max(axis=(0, 1))
        angle = (np.abs(rows[:, :3]).max(axis=(0, 1)) == 0) & (rows[:, 6:].max(axis=(0, 1)) == 0)
        same = np.all((rows == 0) | np.isclose(np.abs(rows), size), axis=(0, 1))
        self._period = np.where(angle & same & (size > 0), 2 * np.pi / np.maximum(size, 1e-12), 0.0)
        self._root_prerotation = Rotation.from_quat(model.joint_prerotations[self._root])

    @classmethod
    def load_model(
        cls, side: str | None = None, model_dir: Any = None, pose_correctives: bool = True
    ) -> MHR:
        return MHR(model_dir=model_dir, pose_correctives=bool(pose_correctives))

    def to(self, backend: str, device: Any = None) -> Adapter:
        self._part_surface()  # built from the NumPy model
        return super().to(backend, device)

    def _model_for(self, backend: str, device: Any, dtype: Any) -> MHR:
        # The pose correctives are large: only the vertices that are evaluated are
        # converted (see _Cache).
        model = copy.copy(self.model)
        model.correctives = None
        return model.to(backend, device=device, dtype=dtype)

    def from_model_params(
        self,
        identity: Any = None,
        model_parameters: Any = None,
        expression: Any = None,
        *,
        apply_correctives: bool = True,  # decided by how the model was loaded
    ) -> Params:
        def rows(value: Any, size: int) -> np.ndarray:
            if value is None:
                return np.zeros((1, size))
            return np.array(value, dtype=np.float64).reshape(-1, size)

        base, identity = rows(model_parameters, NUM_MODEL_PARAMS), rows(identity, NUM_IDENTITY)
        x = {"base": base, "identity": identity}
        if expression is not None:
            expression = np.asarray(expression, dtype=np.float64)
            x["expression"] = expression.reshape(-1, expression.shape[-1])
        batch = max(v.shape[0] for v in x.values())
        x = {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}
        x.update({name: x["base"][:, index] for name, index in self._index.items()})
        x.update({name: x["identity"][:, index] for name, index in self._identity_index.items()})
        return x

    def to_model_params(self, x: Params) -> dict[str, Any]:
        full = np.array(self._model_parameters(x))
        # The fitted angles within half a turn: a fit can leave them whole turns away,
        # which is the same pose.
        fitted = np.concatenate([np.arange(full.shape[1])[i] for i in self._index.values()])
        fitted = fitted[self._period[fitted] > 0]
        period = self._period[fitted]
        full[:, fitted] -= period * np.round(full[:, fitted] / period)
        out = {"model_parameters": full, "identity": self._identity(x)}
        if "expression" in x:
            out["expression"] = np.array(x["expression"])
        # Evaluate the parameters as they were fitted: with the pose correctives if the
        # model has them.
        out["apply_correctives"] = self.pose_correctives
        return out

    def _skeleton_state(self, x: Params, joints: Any = None):
        """Global transforms ``(B, len(joints), 8)`` of ``joints`` (default: all), as
        ``model.skeleton_state`` gives them.

        Only the joints and their ancestors are computed, the joints of one depth together.
        """
        model = self.model
        full = self._model_parameters(x)
        xp = backend_of(full)
        batch = full.shape[0]
        params = (full @ model.parameter_transform.T).reshape(batch, -1, PARAMS_PER_JOINT)
        levels, parents, order = self._plan(joints)
        states = []
        for level, parent in zip(levels, parents):
            prerotation = xp.broadcast_to(model.joint_prerotations[level], (batch, len(level), 4))
            local = xp.concatenate(
                (
                    params[:, level, :3] + model.joint_offsets[level],
                    _quat_mul(prerotation, _euler_xyz_to_quat(params[:, level, 3:6])),
                    2.0 ** params[:, level, 6:7],
                ),
                axis=-1,
            )
            # The parents of a level are all in the level before it.
            states.append(local if parent is None else _state_mul(states[-1][:, parent], local))
        return xp.concatenate(states, axis=1)[:, order]

    def _plan(self, joints: Any = None) -> tuple:
        """How to compute ``joints``: ``(levels, parents, order)``: the joints of each
        depth, where their parents are in the level before, and where the requested
        joints are among all computed ones."""
        key = None if joints is None else np.asarray(joints, dtype=np.int64).tobytes()
        if key not in self._plans:
            count = len(self.model.parents)
            levels = self._levels(joints)
            parents, position = [], np.full(count, -1)
            for depth, level in enumerate(levels):
                parents.append(None if depth == 0 else position[self.model.parents[level]])
                position = np.full(count, -1)
                position[level] = np.arange(len(level))
            computed = np.full(count, -1)
            computed[np.concatenate(levels)] = np.arange(sum(len(level) for level in levels))
            order = computed if joints is None else computed[np.asarray(joints, dtype=np.int64)]
            self._plans[key] = (levels, parents, order)
        return self._plans[key]

    def _correctives(self, x: Params, ids: np.ndarray):
        """``(B, len(ids), 3)`` pose correctives (cm) of the model's vertices ``ids``, as
        ``model.forward`` adds them to the rest shape."""
        model = self.model
        full = self._model_parameters(x)
        xp = backend_of(full)
        batch = full.shape[0]
        params = (full @ model.parameter_transform.T).reshape(batch, -1, PARAMS_PER_JOINT)
        rot = _euler_xyz_to_matrix(params[:, 2:, 3:6])  # the joints that define the pose
        feature = xp.concatenate((rot[..., :, 0], rot[..., :, 1]), axis=-1)
        feature = feature - xp.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], like=feature)
        feature = feature.reshape(batch, -1)
        if xp.name == "numpy":
            hidden = np.maximum(np.asarray((self._corrective_weights @ feature.T).T), 0.0)
            # Only the components that are active for some batch element are read.
            active = np.nonzero(hidden.any(axis=0))[0]
            if active.size == 0:
                return np.zeros((batch, len(ids), 3))
            if len(ids) == self._corrective_cache.source.shape[1]:
                components = np.asarray(self._corrective_cache.source[active])
            else:
                components = self._corrective_cache.vertices(ids)[active]
            components = components.reshape(len(active), -1)
            offsets = hidden[:, active].astype(components.dtype) @ components
            return offsets.reshape(batch, -1, 3).astype(np.float64)
        rows, cols = self._corrective_index
        size = self._corrective_weights.shape[0]
        hidden = xp.index_add(size, rows, self._corrective_values * feature[:, cols])
        hidden = xp.where(hidden > 0.0, hidden, 0.0)
        components = self._corrective_cache.vertices(ids, like=hidden)
        offsets = hidden.to(components.dtype) @ components.reshape(size, -1)
        return offsets.reshape(batch, -1, 3).to(hidden.dtype)

    def _levels(self, joints: Any = None) -> list[np.ndarray]:
        """The joints (all, or ``joints`` and their ancestors) grouped by depth."""
        parents = self.model.parents
        if self._depth is None:
            depth = np.zeros(len(parents), dtype=np.int64)
            for j, p in enumerate(parents):  # parents come before their children
                depth[j] = 0 if p < 0 else depth[p] + 1
            self._depth = depth
        needed = np.ones(len(parents), dtype=bool)
        if joints is not None:
            needed[:] = False
            needed[np.asarray(joints)] = True
            for j in range(len(parents) - 1, 0, -1):
                if needed[j] and parents[j] >= 0:
                    needed[parents[j]] = True
        return [
            np.nonzero(needed & (self._depth == d))[0]
            for d in range(self._depth.max() + 1)
            if np.any(needed & (self._depth == d))
        ]

    # --- surface ------------------------------------------------------------------------

    def _surface_vertex_ids(self) -> np.ndarray:
        """Vertices of the model that make up the surface of this part."""
        return np.arange(self.model.num_vertices)

    def _part_surface(self) -> dict[str, np.ndarray]:
        if self._surface is None:
            model = self.model
            ids = self._surface_vertex_ids()
            local = np.full(model.num_vertices, -1)
            local[ids] = np.arange(len(ids))
            faces = local[model.faces]
            self._surface = {
                "ids": ids,
                "faces": faces[(faces >= 0).all(axis=1)],
                "base": model.base_shape[ids],
                "shape_vectors": np.asarray(model.shape_vectors[:, ids]),
                "skin_indices": model.skin_indices[ids],
                "skin_weights": model.skin_weights[ids],
            }
        return self._surface

    @property
    def surface_faces(self) -> np.ndarray:
        return self._part_surface()["faces"]

    def surface_vertices(self, x: Params, index: np.ndarray | None = None):
        """Vertices as ``model.forward`` gives them (with the pose correctives if the
        model was loaded with them)."""
        surface = self._part_surface()
        ids = surface["ids"] if index is None else surface["ids"][np.asarray(index)]
        index = slice(None) if index is None else np.asarray(index)
        coeffs = self._identity(x)
        xp = backend_of(coeffs)
        if "expression" in x:
            coeffs = xp.concatenate((coeffs, x["expression"]), axis=1)
        vectors = surface["shape_vectors"][: coeffs.shape[1], index]
        rest = surface["base"][index] + (coeffs @ vectors.reshape(len(vectors), -1)).reshape(
            coeffs.shape[0], -1, 3
        )
        if self.pose_correctives:
            rest = rest + self._correctives(x, ids)
        # Linear blend skinning: each joint transform is a 4x3 matrix (scaled rotation,
        # then translation, acting on row vectors).
        weights = surface["skin_weights"][index]
        used, column = np.unique(surface["skin_indices"][index], return_inverse=True)
        column = column.reshape(weights.shape)
        state = _state_mul(self._skeleton_state(x, used), self.model.inverse_bind_pose[used])
        rotation = state[..., None, 7:] * _quat_rotate(
            state[:, :, None, 3:7], xp.eye(3, like=state)
        )
        transform = xp.concatenate((rotation, state[..., None, :3]), axis=-2)  # (B, U, 4, 3)
        blended = _blend(weights, column, transform)  # (B, N, 4, 3)
        moved = xp.einsum("bni,bnij->bnj", rest, blended[:, :, :3]) + blended[:, :, 3]
        return moved * CM_TO_M

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        full = self._model_parameters(x)
        local = full @ self._root_rows.T  # (B, 6) joint parameters of the root
        offset = self.model.joint_offsets[self._root]
        pre = self._root_prerotation
        moved = Rotation.from_matrix(rotation)
        # Local rotation of the root is pre * euler; "xyz" is R = Rz @ Ry @ Rx, as in MHR.
        euler = (pre.inv() * moved * pre * Rotation.from_euler("xyz", local[:, 3:])).as_euler("xyz")
        position = moved.apply(local[:, :3] + offset) + translation / CM_TO_M - offset
        # Solve for the six root parameters that give these joint parameters.
        index = self._index["root"]
        rest = full.copy()
        rest[:, index] = 0.0
        wanted = np.concatenate((position, euler), axis=1) - rest @ self._root_rows.T
        out = dict(x)
        out["root"] = np.linalg.solve(self._root_rows[:, index], wanted.T).T
        return out

    def _identity(self, x: Params):
        return _overwrite(x["identity"], self._identity_index, x)

    def _model_parameters(self, x: Params):
        return _overwrite(x["base"], self._index, x)


def _overwrite(base, groups: dict, x: Params):
    """``base (B, n)`` with the entries ``groups[name]`` taken from ``x[name]``."""
    size = base.shape[1]
    index = np.concatenate([np.arange(size)[index] for index in groups.values()])
    xp = backend_of(base, *(x[name] for name in groups))
    values = xp.concatenate([x[name] for name in groups], axis=1)
    scatter = np.eye(size)[index]  # (k, n): one row per overwritten entry
    keep = 1.0 - scatter.sum(axis=0)
    return base * xp.asarray(keep, like=values) + values @ xp.asarray(scatter, like=values)


def _blend(weights, column: np.ndarray, transform):
    """``sum_k weights[n, k] * transform[:, column[n, k]]``: ``(B, U, 4, 3) -> (B, N, 4, 3)``."""
    if not is_tensor(transform):
        # One sparse product.
        batch, used = transform.shape[:2]
        row = np.repeat(np.arange(weights.shape[0]), weights.shape[1])
        blend = scipy.sparse.csr_matrix(
            (weights.ravel(), (row, column.ravel())), shape=(weights.shape[0], used)
        )
        blended = blend @ transform.transpose(1, 0, 2, 3).reshape(used, -1)
        return blended.reshape(-1, batch, 4, 3).transpose(1, 0, 2, 3)
    blended = None
    for k in range(weights.shape[1]):
        term = weights[:, k, None, None] * transform[:, column[:, k]]
        blended = term if blended is None else blended + term
    return blended


class _Cache:
    """The pose correctives of the vertices that a fit evaluates.

    Reading them from the model (a large array, on disk) takes seconds, and a fit
    evaluates the same vertices many times. Shared by the copies of an adapter.
    """

    def __init__(self, source: Any, size: int = 6) -> None:
        self.source = source  # (H, V, 3), possibly a memmap
        self._size = size
        self._items: dict[Any, Any] = {}

    def vertices(self, ids: np.ndarray, like: Any = None):
        """``source[:, ids]``, as a tensor on the device of ``like`` if that is one."""
        key = (ids.tobytes(), None if like is None else str(like.device))
        if key not in self._items:
            if len(self._items) >= self._size:
                self._items.pop(next(iter(self._items)))
            values = self._items.get((key[0], None))
            if values is None:
                values = np.ascontiguousarray(self.source[:, ids])
            if like is not None:
                values = backend_of(like).torch.as_tensor(values).to(like.device)
            self._items[key] = values
        return self._items[key]


class MhrHand(_MhrPart):
    """One hand of MHR: groups ``root``, ``fingers``, ``scales`` and ``hand_identity``."""

    def __init__(self, model: MHR, side: str | None = None) -> None:
        side = side or "right"
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        self._init_root(model)
        self.side = side
        prefix = side[0] + "_"
        names = model.parameter_names

        joints = [f"{prefix}wrist"] + [
            f"{prefix}{finger}{k}" for finger in FINGERS for k in ("1", "2", "3", "_null")
        ]
        self._joints = [model.joint_index(n) for n in joints]
        finger_prefixes = tuple(prefix + finger for finger in FINGERS)
        self._index = {
            "root": [names.index(n) for n in _ROOT_PARAMS],
            "fingers": [i for i, n in enumerate(names) if n.startswith(finger_prefixes)],
            "scales": [i for i, n in enumerate(names) if n.startswith(f"scale_{prefix}")],
        }
        self.groups = (
            ParamGroup("root", 6, "global"),
            ParamGroup("fingers", len(self._index["fingers"]), "pose", prior=1e-4),
            ParamGroup("scales", len(self._index["scales"]), "shape", prior=1e-3),
            # Weaker, the components work against each other and the skin gets uneven.
            ParamGroup("hand_identity", 5, "surface", prior=1e-2),
        )
        self._identity_index = {"hand_identity": _HAND_IDENTITY}
        self._wrist = self._joints[0]

    def keypoints(self, x: Params) -> np.ndarray:
        return self._skeleton_state(x, self._joints)[..., :3] * CM_TO_M

    def _surface_vertex_ids(self) -> np.ndarray:
        """The vertices skinned mainly to the wrist and the finger joints."""
        model = self.model
        in_hand = np.zeros(len(model.parents), dtype=bool)
        in_hand[self._wrist] = True
        for j, p in enumerate(model.parents):  # topologically sorted
            if p >= 0 and in_hand[p]:
                in_hand[j] = True
        weight = (model.skin_weights * in_hand[model.skin_indices]).sum(axis=1)
        return np.nonzero(weight >= _SURFACE_WEIGHT)[0]


# Keypoint -> MHR joint. spine3 and the collars are left out: MHR places those joints
# elsewhere in the body than the SMPL family does.
_BODY_JOINTS = {
    "pelvis": "root",
    "spine1": "c_spine1",
    "spine2": "c_spine2",
    "neck": "c_neck",
    "head": "c_head",
    **{
        f"{side}_{name}": f"{side[0]}_{joint}"
        for side in SIDES
        for name, joint in (
            ("hip", "upleg"),
            ("knee", "lowleg"),
            ("ankle", "foot"),
            ("foot", "ball"),
            ("shoulder", "uparm"),
            ("elbow", "lowarm"),
            ("wrist", "wrist"),
            ("hand", "middle1"),
        )
    },
}
_ANKLE_JOINTS = ("talocrural", "subtalar", "transversetarsal")  # move with the ankle
_BODY_IDENTITY = slice(0, NUM_IDENTITY)  # body, head and hands
_FINGER_JOINTS = {
    f"{side}_{finger}{k}": f"{side[0]}_{finger}{k}"
    for side in SIDES
    for finger in FINGERS
    for k in (1, 2, 3)
}
# Surface mappings between MHR (LOD 1) and SMPL / SMPL-X, from the MHR repository: for each
# vertex of one mesh, a triangle of the other and barycentric coordinates in it.
_MAPPING_DIRS = (
    "mhr/mhr_smpl_conversion/assets",
    "mhr_smpl_conversion/assets",
    "mhr/tools/mhr_smpl_conversion/assets",
    "MHR/tools/mhr_smpl_conversion/assets",
    "tools/mhr_smpl_conversion/assets",
)
# Model -> name in the mapping files. SMPL+H has the mesh of SMPL (same triangles), so
# the mappings of SMPL hold for it.
_MAPPED_MODELS = {"smpl": "smpl", "smplh": "smpl", "smplx": "smplx"}
_MAPPING_VERTICES = 18439  # of the LOD 1 mesh
_NOT_BODY_SCALES = ("scale_eye",)
#: Weight of the prior on the "flexible" rotations of the body (further rotations of the
#: spine and the feet, on top of the parameters that bend them): a radian costs as much as
#: a keypoint error of this many metres. Each of them turns a joint that another parameter
#: turns as well, so without it a fit turns the one and the other back.
FLEXIBLE_PRIOR = 0.02
#: Weight of the prior on the difference between the two parameters that bend (lean,
#: twist) the lower and the upper spine, as for the SMPL family: the surface of the trunk
#: hardly tells the one from the other, so without it a fit bends the one and the other
#: back, which folds the trunk. A spine that bends evenly costs nothing.
SPINE_PRIOR = 0.02
_SPINE = ("spine_twist", "spine_lean", "spine_bend")
_ROTATIONS = ("_rx_flexible", "_ry_flexible", "_rz_flexible")
# A vertex moves with the fingers if this much of its skinning is on the joints beyond a
# wrist. Next to a model that cannot pose its fingers those vertices are not matched; the
# palm and the back of the hand are, or nothing would say how the hand is turned.
_FINGER_WEIGHT = 0.5


class MhrBody(_MhrPart, BodyAdapter):
    """The whole body of MHR: groups ``root``, ``body_pose``, ``fingers``, ``expression``,
    ``scales``, ``finger_scales`` and ``body_identity``."""

    has_fingers = True

    def __init__(self, model: MHR, side: str | None = None) -> None:
        self._init_root(model)
        names = model.parameter_names
        fingers = tuple(f"{s[0]}_{finger}" for s in SIDES for finger in FINGERS)
        is_scale = [n.startswith("scale_") for n in names]
        finger_scales = tuple(f"scale_{name}" for name in fingers)
        pose = [
            i
            for i, n in enumerate(names)
            if not is_scale[i] and n not in _ROOT_PARAMS and not n.startswith(fingers)
        ]
        self._index = {
            "root": [names.index(n) for n in _ROOT_PARAMS],
            "body_pose": pose,
            "fingers": [i for i, n in enumerate(names) if n.startswith(fingers)],
            "scales": [
                i
                for i, n in enumerate(names)
                if is_scale[i] and not n.startswith(_NOT_BODY_SCALES + finger_scales)
            ],
            "finger_scales": [i for i, n in enumerate(names) if n.startswith(finger_scales)],
        }
        self._identity_index = {"body_identity": _BODY_IDENTITY}
        rotations = [k for k, i in enumerate(pose) if names[i].endswith(_ROTATIONS)]
        flexible = np.eye(len(pose))[rotations]
        at = {names[i]: k for k, i in enumerate(pose)}
        spine = np.zeros((len(_SPINE), len(pose)))
        for row, name in zip(spine, _SPINE):
            row[at[f"{name}0"]], row[at[f"{name}1"]] = 1.0, -1.0
        self.groups = (
            ParamGroup("root", 6, "global"),
            ParamGroup(
                "body_pose",
                len(pose),
                "pose",
                prior=1e-3,
                penalties={
                    "flexible": Penalty(FLEXIBLE_PRIOR, flexible),
                    "spine": Penalty(SPINE_PRIOR, spine),
                },
            ),
            ParamGroup("fingers", len(self._index["fingers"]), "pose", prior=1e-4, fingers=True),
            ParamGroup("expression", NUM_EXPRESSION, "pose", prior=1e-2, facial=True),
            ParamGroup("scales", len(self._index["scales"]), "shape", prior=1e-3),
            ParamGroup(
                "finger_scales",
                len(self._index["finger_scales"]),
                "shape",
                prior=1e-3,
                fingers=True,
            ),
            ParamGroup("body_identity", NUM_IDENTITY, "surface", prior=1e-3),
        )
        names = (*_BODY_JOINTS.values(), *_FINGER_JOINTS.values())
        self._joints = [model.joint_index(j) for j in names]
        beyond = np.zeros(len(model.parents), dtype=bool)
        wrists = [model.joint_index(f"{side[0]}_wrist") for side in SIDES]
        for j, parent in enumerate(model.parents):  # parents come before their children
            beyond[j] = parent in wrists or (parent >= 0 and beyond[parent])
        self._finger_weight = (model.skin_weights * beyond[model.skin_indices]).sum(axis=1)

        # Points on the surface, found in the rest pose (in metres).
        rest = model.forward(apply_correctives=False)
        dominant = model.skin_indices[np.arange(model.num_vertices), model.skin_weights.argmax(1)]
        for side in SIDES:  # the heel moves with the joints below the ankle
            for joint in _ANKLE_JOINTS:
                dominant = np.where(
                    dominant == model.joint_index(f"{side[0]}_{joint}"),
                    model.joint_index(f"{side[0]}_foot"),
                    dominant,
                )
        landmarks = {
            name: (model.joint_index(joint), rest.joints[0, model.joint_index(joint)])
            for name, joint in _BODY_JOINTS.items()
        }
        extremities = extremity_vertices(rest.vertices[0], dominant, landmarks)
        self._extremities = np.array([extremities[n] for n in BODY_EXTREMITIES])
        self.keypoint_names = tuple(_BODY_JOINTS) + tuple(_FINGER_JOINTS) + BODY_EXTREMITIES

    def from_model_params(
        self,
        identity: Any = None,
        model_parameters: Any = None,
        expression: Any = None,
        **options: Any,
    ) -> Params:
        if expression is None:  # the face is part of the surface
            expression = np.zeros((1, NUM_EXPRESSION))
        return super().from_model_params(identity, model_parameters, expression, **options)

    def keypoints(self, x: Params) -> np.ndarray:
        joints = self._skeleton_state(x, self._joints)[..., :3] * CM_TO_M
        surface = self.surface_vertices(x, self._extremities)
        return backend_of(joints).concatenate((joints, surface), axis=1)

    # --- known correspondence with SMPL and SMPL-X -----------------------------------

    def _mapping(self, name: str, faces: np.ndarray, num_vertices: int):
        """The matrix of a mapping file, or None if it cannot be used: ``matrix @ vertices``
        are points on the mesh with ``faces``, one per vertex of the other mesh."""
        if self.model.num_vertices != _MAPPING_VERTICES:
            return None
        root = resolve_model_dir(self.model_dir)
        folder = next((root / d for d in _MAPPING_DIRS if (root / d / name).is_file()), None)
        if folder is None:
            return None
        with np.load(folder / name) as data:
            triangles, weights = data["triangle_ids"], data["baryc_coords"]
        if triangles.max() >= len(faces):
            return None
        rows = np.repeat(np.arange(len(triangles)), 3)
        return scipy.sparse.csr_matrix(
            (weights.ravel(), (rows, faces[triangles].ravel())),
            shape=(len(triangles), num_vertices),
        )

    def vertex_correspondence(self, source: Adapter):
        if source.part != "body" or source.model_name not in _MAPPED_MODELS:
            return None
        matrix = self._mapping(
            f"{_MAPPED_MODELS[source.model_name]}2mhr_mapping.npz",
            source.surface_faces,
            source.model.num_vertices,
        )
        if matrix is None or matrix.shape[0] != self.model.num_vertices:
            return None
        keep = np.ones(matrix.shape[0], dtype=bool)
        if not source.has_fingers:  # fingers that cannot be posed
            keep = self._finger_weight < _FINGER_WEIGHT
        return matrix, np.nonzero(keep)[0]

    def correspondence_to(self, target: Adapter):
        if target.part != "body" or target.model_name not in _MAPPED_MODELS:
            return None
        matrix = self._mapping(
            f"mhr2{_MAPPED_MODELS[target.model_name]}_mapping.npz",
            self.model.faces,
            self.model.num_vertices,
        )
        if matrix is None or matrix.shape[0] != target.model.num_vertices:
            return None
        keep = np.ones(matrix.shape[0], dtype=bool)
        if not target.has_fingers:  # on a finger of MHR
            keep = np.asarray(matrix @ self._finger_weight).ravel() < _FINGER_WEIGHT
        return matrix, np.nonzero(keep)[0]
