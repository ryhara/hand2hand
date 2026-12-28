from __future__ import annotations

import numpy as np
import pytest

from hand2hand.models.mhr import MHR, NUM_EXPRESSION, NUM_IDENTITY, NUM_MODEL_PARAMS
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

DUMMY_JOINTS = [
    ("body_world", -1),
    ("root", 0),
    ("r_wrist", 1),
    ("r_index1", 2),
    ("r_index_null", 3),
    ("r_middle1", 2),
    ("r_pinky1", 2),
    ("l_wrist", 1),
    ("l_index1", 7),
    ("l_middle1", 7),
    ("l_pinky1", 7),
]


def _random_quat(rng, n):
    q = rng.normal(size=(n, 4))
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _invert_state(state: np.ndarray) -> np.ndarray:
    """Inverse of similarity transforms ``[t, q, s]``."""
    t, q, s = state[:, :3], state[:, 3:7], state[:, 7:]
    q_inv = q * np.array([-1.0, -1.0, -1.0, 1.0])
    u, w = q_inv[:, :3], q_inv[:, 3:]
    uv = np.cross(u, t)
    rotated = t + 2.0 * (w * uv + np.cross(u, uv))
    return np.concatenate((-rotated / s, q_inv, 1.0 / s), axis=1)


def make_dummy_mhr(seed: int = 0, n_verts: int = 80, n_hidden: int = 16) -> tuple[dict, dict]:
    """Random rig and LOD arrays in the layout of MHR's converted assets (no real data)."""
    rng = np.random.default_rng(seed)
    names = [n for n, _ in DUMMY_JOINTS]
    parents = np.array([p for _, p in DUMMY_JOINTS], dtype=np.int32)
    n_joints = len(names)
    n_params = NUM_MODEL_PARAMS + NUM_IDENTITY + NUM_EXPRESSION
    transform = rng.normal(size=(n_joints * 7, n_params)) * 0.2
    transform *= rng.random(transform.shape) < 0.3
    transform[:, NUM_MODEL_PARAMS:] = 0.0
    mask = rng.random((n_hidden, (n_joints - 2) * 6)) < 0.3
    rig = {
        "schema_version": np.array([1]),
        "joint_names": np.array(names),
        "parameter_names": np.array([f"param_{i}" for i in range(n_params)]),
        "joint_parents": parents,
        "joint_offsets": (rng.normal(size=(n_joints, 3)) * 10).astype(np.float32),
        "joint_prerotations": _random_quat(rng, n_joints).astype(np.float32),
        "parameter_transform": transform.astype(np.float32),
        "limit_min": np.array([-1.0], dtype=np.float32),
        "limit_max": np.array([1.0], dtype=np.float32),
        "limit_weight": np.array([1.0], dtype=np.float32),
        "limit_parameter_index": np.array([0], dtype=np.int32),
        "posedirs_sparse_mask": mask,
        "0.sparse_indices": np.stack(mask.nonzero()).astype(np.int64),
        "0.sparse_weight": rng.normal(size=int(mask.sum())).astype(np.float32),
        "inverse_bind_pose": np.zeros((n_joints, 8), dtype=np.float32),
    }
    skin_indices = rng.integers(0, n_joints, size=(n_verts, 4)).astype(np.int32)
    skin_indices[: n_verts // 2, 0] = 3  # make some vertices belong to the right hand
    weights = rng.random((n_verts, 4))
    weights[: n_verts // 2, 0] += 4.0
    lod = {
        "schema_version": np.array([1]),
        "lod": np.array([1]),
        "base_shape": (rng.normal(size=(n_verts, 3)) * 30).astype(np.float32),
        "shape_vectors": (
            rng.normal(size=(NUM_IDENTITY + NUM_EXPRESSION, n_verts, 3)) * 0.5
        ).astype(np.float32),
        "faces": rng.integers(0, n_verts, size=(40, 3)).astype(np.int32),
        "skin_indices": skin_indices,
        "skin_weights": (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32),
        "corrective_blendshapes": (rng.normal(size=(n_hidden, n_verts, 3)) * 0.3).astype(
            np.float32
        ),
    }
    # Bind pose = rest pose, so that zero parameters give the base shape.
    rest = MHR.from_arrays(rig, lod).skeleton_state(np.zeros((1, n_joints, 7)))[0]
    rig["inverse_bind_pose"] = _invert_state(rest).astype(np.float32)
    return rig, lod


@pytest.fixture
def dummy():
    rig, lod = make_dummy_mhr()
    return rig, lod, MHR.from_arrays(rig, lod)


@pytest.fixture
def real_model_dir():
    return real_model_dir_or_skip("mhr/assets/rig.npz")


def test_zero_parameters_give_base_shape(dummy):
    _, lod, model = dummy
    out = model()
    np.testing.assert_allclose(out.vertices[0], lod["base_shape"] * 0.01, atol=1e-6)


def test_blend_shapes_are_linear_at_zero_pose(dummy):
    _, lod, model = dummy
    rng = np.random.default_rng(1)
    identity, expression = rng.normal(size=NUM_IDENTITY), rng.normal(size=NUM_EXPRESSION)
    out = model(identity=identity, expression=expression)
    coeffs = np.concatenate([identity, expression])
    expected = lod["base_shape"] + np.einsum("nvd,n->vd", lod["shape_vectors"], coeffs)
    np.testing.assert_allclose(out.vertices[0], expected * 0.01, atol=1e-6)


def test_correctives_vanish_at_zero_pose(dummy):
    _, _, model = dummy
    identity = np.random.default_rng(2).normal(size=NUM_IDENTITY)
    np.testing.assert_allclose(
        model(identity=identity).vertices,
        model(identity=identity, apply_correctives=False).vertices,
        atol=1e-12,
    )


def test_correctives_change_posed_mesh(dummy):
    _, _, model = dummy
    params = np.random.default_rng(3).normal(size=NUM_MODEL_PARAMS) * 0.5
    with_corr = model(model_parameters=params).vertices
    without = model(model_parameters=params, apply_correctives=False).vertices
    assert np.abs(with_corr - without).max() > 1e-6


def test_batch(dummy):
    _, _, model = dummy
    params = np.random.default_rng(4).normal(size=(3, NUM_MODEL_PARAMS)) * 0.5
    batched = model(model_parameters=params)
    for i in range(3):
        np.testing.assert_allclose(
            batched.vertices[i], model(model_parameters=params[i]).vertices[0], atol=1e-12
        )


def test_load_from_files(tmp_path, dummy):
    rig, lod, model = dummy
    np.savez(tmp_path / "rig.npz", **rig)
    np.savez(tmp_path / "lod1.npz", **lod)
    loaded = MHR(lod=1, model_dir=tmp_path)
    params = np.random.default_rng(5).normal(size=NUM_MODEL_PARAMS) * 0.5
    np.testing.assert_allclose(
        loaded(model_parameters=params).vertices, model(model_parameters=params).vertices, atol=1e-9
    )


def test_missing_model_has_helpful_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="facebookresearch/MHR"):
        MHR(model_dir=tmp_path)


def test_real_model_loads(real_model_dir):
    model = MHR(lod=1, model_dir=real_model_dir, pose_correctives=False)
    assert model.num_vertices == 18439
    assert len(model.joint_names) == 127
    out = model()
    np.testing.assert_allclose(out.vertices[0], model.base_shape * 0.01, atol=1e-5)
    # Standing on the ground, about 1.7 m tall.
    assert 1.5 < out.vertices[0, :, 1].max() < 2.0
