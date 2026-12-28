"""MHR: Momentum Human Rig (Meta, 2025).

Official repository: https://github.com/facebookresearch/MHR

hand2hand evaluates MHR with numpy from the converted assets that MHR publishes for
each release (``rig.npz`` and ``lod<N>.npz``; ``mhr-download-assets --lod <N>``).
The forward pass follows the published model: identity and expression blend shapes,
a linear parameter transform to per-joint parameters, forward kinematics with
quaternions and uniform scale, non-linear pose correctives, and linear blend skinning.

Outputs are in metres (the assets are in centimetres).

Usage::

    mhr = hand2hand.load_model("mhr")  # a body with hands and face
    out = mhr(identity=np.zeros(45), model_parameters=np.zeros(204), expression=np.zeros(72))

``pose_correctives=False`` loads the model without its pose correctives.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from hand2hand.backend import backend_of, get_backend
from hand2hand.io.npz import load_npz
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="mhr",
    display_name="MHR",
    url="https://github.com/facebookresearch/MHR",
    license="Apache-2.0",
    redistributable=True,
)

NUM_IDENTITY = 45
NUM_EXPRESSION = 72
NUM_MODEL_PARAMS = 204
PARAMS_PER_JOINT = 7
CM_TO_M = 0.01
_LN2 = np.log(2.0)
_ASSET_DIRS = ("mhr/assets", "mhr", "assets")


# --- quaternion helpers (x, y, z, w) -------------------------------------------------


def _unstack(x):
    return tuple(x[..., k] for k in range(x.shape[-1]))


def _normalize(xp, q):
    return q / xp.sqrt(xp.sum(q * q, axis=-1, keepdims=True))


def _quat_mul(a, b):
    xp = backend_of(a, b)
    ax, ay, az, aw = _unstack(a)
    bx, by, bz, bw = _unstack(b)
    return xp.stack(
        (
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
            aw * bw - ax * bx - ay * by - az * bz,
        ),
        axis=-1,
    )


def _quat_rotate(q, v):
    xp = backend_of(q, v)
    q = _normalize(xp, q)
    u, w = q[..., :3], q[..., 3:]
    uv = xp.cross(u, v)
    return v + 2.0 * (w * uv + xp.cross(u, uv))


def _euler_xyz_to_quat(e):
    """Rotation R = Rz @ Ry @ Rx as a quaternion."""
    xp = backend_of(e)
    half = e * 0.5
    cx, cy, cz = _unstack(xp.cos(half))
    sx, sy, sz = _unstack(xp.sin(half))
    return xp.stack(
        (
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz,
        ),
        axis=-1,
    )


def _euler_xyz_to_matrix(e):
    """``(..., 3) -> (..., 3, 3)``, R = Rz @ Ry @ Rx."""
    xp = backend_of(e)
    cx, cy, cz = _unstack(xp.cos(e))
    sx, sy, sz = _unstack(xp.sin(e))
    m = xp.stack(
        (
            cy * cz, sx * sy * cz - cx * sz, cx * sy * cz + sx * sz,
            cy * sz, sx * sy * sz + cx * cz, cx * sy * sz - sx * cz,
            -sy, sx * cy, cx * cy,
        ),
        axis=-1,
    )  # fmt: skip
    return m.reshape(*e.shape[:-1], 3, 3)


def _state_mul(a, b):
    """Compose similarity transforms stored as ``[t(3), q(4), s(1)]``: a ∘ b."""
    xp = backend_of(a, b)
    at, aq, as_ = a[..., :3], a[..., 3:7], a[..., 7:]
    bt, bq, bs = b[..., :3], b[..., 3:7], b[..., 7:]
    aq, bq = _normalize(xp, aq), _normalize(xp, bq)
    return xp.concatenate((at + as_ * _quat_rotate(aq, bt), _quat_mul(aq, bq), as_ * bs), axis=-1)


class MHR(HandModel):
    """MHR full-body model (body, hands and face).

    Args:
        lod: Level of detail (0-6). ``lod<N>.npz`` must be present.
        model_dir: Directory with ``rig.npz`` and ``lod<N>.npz``, or the model root
            (``<root>/mhr/assets`` is searched, as extracted by ``mhr-download-assets``).
        pose_correctives: Load the non-linear pose correctives (a large array,
            memory-mapped from the file).
    """

    info = INFO

    def __init__(
        self, lod: int = 1, model_dir: PathLike | None = None, *, pose_correctives: bool = True
    ) -> None:
        kwargs = dict(
            candidates=_ASSET_DIRS,
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        rig_path = find_model_file("rig.npz", **kwargs)
        lod_path = find_model_file(f"lod{lod}.npz", **kwargs)
        rig = load_npz(rig_path)
        lod_names = ["base_shape", "shape_vectors", "faces", "skin_indices", "skin_weights"]
        lod_data = load_npz(
            lod_path,
            lod_names + (["corrective_blendshapes"] if pose_correctives else []),
            mmap=("corrective_blendshapes",) if pose_correctives else (),
        )
        self.lod = lod
        self.paths = (Path(rig_path), Path(lod_path))
        self._init(rig, lod_data)

    @classmethod
    def from_arrays(cls, rig: dict, lod: dict, lod_level: int = 1) -> MHR:
        """Build from already-loaded arrays (e.g. for tests)."""
        obj = cls.__new__(cls)
        obj.lod = lod_level
        obj.paths = None
        obj._init(rig, lod)
        return obj

    def _init(self, rig: dict, lod: dict) -> None:
        f64 = lambda a: np.asarray(a, dtype=np.float64)  # noqa: E731
        self.joint_names = tuple(str(n) for n in rig["joint_names"])
        self.parameter_names = tuple(str(n) for n in rig["parameter_names"][:NUM_MODEL_PARAMS])
        self.parents = np.asarray(rig["joint_parents"], dtype=np.int64)
        if any(self.parents[j] >= j for j in range(1, len(self.parents))):
            raise ValueError("MHR joints must be topologically sorted")
        self.joint_offsets = f64(rig["joint_offsets"])
        self.joint_prerotations = f64(rig["joint_prerotations"])
        self.parameter_transform = f64(rig["parameter_transform"])[:, :NUM_MODEL_PARAMS]
        self.inverse_bind_pose = f64(rig["inverse_bind_pose"])
        self.base_shape = f64(lod["base_shape"])
        self.shape_vectors = f64(lod["shape_vectors"])
        self.faces = np.asarray(lod["faces"], dtype=np.int64)
        self.skin_indices = np.asarray(lod["skin_indices"], dtype=np.int64)
        self.skin_weights = f64(lod["skin_weights"])

        self.correctives = lod.get("corrective_blendshapes")  # (H, V, 3), possibly memmap
        if self.correctives is not None:
            rows, cols = np.asarray(rig["0.sparse_indices"], dtype=np.int64)
            self._corr_rows, self._corr_cols = rows, cols
            self._corr_weights = f64(rig["0.sparse_weight"])
            self._num_hidden = int(np.asarray(rig["posedirs_sparse_mask"]).shape[0])

    @property
    def num_vertices(self) -> int:
        return self.base_shape.shape[0]

    def joint_index(self, name: str) -> int:
        return self.joint_names.index(name)

    def to(self, backend: str | None = None, *, device=None, dtype=None) -> MHR:
        """See :meth:`HandModel.to`. With torch, the pose correctives (a large array kept on
        disk for NumPy) are loaded onto the device, in their own precision (float32)."""
        model = super().to(backend, device=device, dtype=dtype)
        if model.correctives is not None and model.backend == "torch":
            torch = get_backend("torch").torch
            model.correctives = torch.from_numpy(np.array(self.correctives)).to(device)
        return model

    def forward(
        self,
        identity: np.ndarray | None = None,
        model_parameters: np.ndarray | None = None,
        expression: np.ndarray | None = None,
        *,
        apply_correctives: bool = True,
    ) -> ModelOutput:
        """Run the MHR forward pass.

        Args:
            identity: ``(B, 45)`` identity coefficients (20 body, 20 head, 5 hands).
            model_parameters: ``(B, 204)`` rigid, pose and scale parameters
                (see ``parameter_names``). Translations are in centimetres, as in MHR.
            expression: ``(B, 72)`` facial expression coefficients.
            apply_correctives: Apply the pose correctives (if they were loaded).

        Returns:
            Vertices ``(B, V, 3)`` and joint positions ``(B, 127, 3)`` in metres.
        """
        xp, like = backend_of(self.base_shape), self.base_shape
        identity = _to_2d(identity, NUM_IDENTITY, like)
        model_parameters = _to_2d(model_parameters, NUM_MODEL_PARAMS, like)
        expression = _to_2d(expression, NUM_EXPRESSION, like)
        batch = max(identity.shape[0], model_parameters.shape[0], expression.shape[0])
        identity, model_parameters, expression = (
            xp.broadcast_to(x, (batch, x.shape[1]))
            for x in (identity, model_parameters, expression)
        )

        coeffs = xp.concatenate([identity, expression], axis=1)
        rest = self.base_shape + xp.einsum("nvd,bn->bvd", self.shape_vectors, coeffs)

        joint_params = (model_parameters @ self.parameter_transform.T).reshape(
            batch, -1, PARAMS_PER_JOINT
        )
        state = self.skeleton_state(joint_params)

        if apply_correctives and self.correctives is not None:
            rest = rest + self._pose_correctives(joint_params)

        vertices = self._skin(state, rest)
        return ModelOutput(
            vertices=vertices * CM_TO_M, joints=state[..., :3] * CM_TO_M, faces=self.faces
        )

    def __call__(self, *args, **kwargs) -> ModelOutput:
        return self.forward(*args, **kwargs)

    def skeleton_state(self, joint_params):
        """Global joint transforms ``(B, J, 8)``: translation (cm), quaternion, scale."""
        xp = backend_of(joint_params)
        prerotations = xp.broadcast_to(self.joint_prerotations, (*joint_params.shape[:-1], 4))
        local = xp.concatenate(
            (
                joint_params[..., :3] + self.joint_offsets,
                _quat_mul(prerotations, _euler_xyz_to_quat(joint_params[..., 3:6])),
                xp.exp(_LN2 * joint_params[..., 6:7]),
            ),
            axis=-1,
        )
        state = []
        for j, p in enumerate(self.parents):
            state.append(local[:, j] if p < 0 else _state_mul(state[int(p)], local[:, j]))
        return xp.stack(state, axis=1)

    def _pose_correctives(self, joint_params):
        xp = backend_of(joint_params)
        rot = _euler_xyz_to_matrix(joint_params[:, 2:, 3:6])  # joints that define local pose
        feat = xp.concatenate((rot[..., :, 0], rot[..., :, 1]), axis=-1)  # 6D representation
        feat = feat - xp.asarray([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], like=feat)
        feat = feat.reshape(feat.shape[0], -1)
        hidden = xp.index_add(
            self._num_hidden, self._corr_rows, self._corr_weights * feat[:, self._corr_cols]
        )
        hidden = xp.where(hidden > 0.0, hidden, 0.0)
        # Only the components that are active for some batch element are read.
        active = np.nonzero(xp.to_numpy(hidden != 0.0).any(axis=0))[0]
        if active.size == 0:
            return xp.zeros((feat.shape[0], self.num_vertices, 3), like=feat)
        comps = xp.asarray(self.correctives[active], like=feat)
        return xp.einsum("bh,hvd->bvd", hidden[:, active], comps)

    def _skin(self, state, rest):
        xp = backend_of(state)
        joint_state = _state_mul(state, self.inverse_bind_pose)  # (B, J, 8)
        js = joint_state[:, self.skin_indices]  # (B, V, K, 8)
        p = rest[:, :, None, :]
        moved = js[..., :3] + _quat_rotate(js[..., 3:7], js[..., 7:] * p)
        return xp.einsum("bvkd,vk->bvd", moved, self.skin_weights)


def _to_2d(x, size: int, like):
    """``x`` as a ``(B, size)`` array of the type of ``like`` (zeros if None)."""
    xp = backend_of(like)
    if x is None:
        return xp.zeros((1, size), like=like)
    x = xp.asarray(x, like=like)
    x = x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])
    if x.shape[1] != size:
        raise ValueError(f"Expected {size} values, got {x.shape[1]}")
    return x
