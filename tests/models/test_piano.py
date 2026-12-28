from __future__ import annotations

import pickle

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix
from hand2hand.models.piano import JOINT_NAMES, NUM_HAND_POSE, PARENTS, PIANO
from hand2hand.models.registry import load_model
from tests.conftest import real_model_dir_or_skip

MIRROR = np.array([-1.0, 1.0, 1.0])
N, N_BETAS = 40, 33


def make_dummy_piano_dict(seed: int = 0) -> dict:
    """Random data in the layout of ``PIANO_RIGHT_dict.pkl`` (millimetres, no real data)."""
    rng = np.random.default_rng(seed)

    def rows(shape, density=0.3):
        w = rng.random(shape) * (rng.random(shape) < density)
        w[:, 0] += 1e-3
        return w / w.sum(axis=1, keepdims=True)

    return {
        "shape_mean": (rng.normal(size=(N, 3)) * 50.0).astype(np.float32),
        "shape_basis": (rng.normal(size=(N_BETAS, 3 * N)) * 0.05).astype(np.float32),
        "faces": rng.integers(0, N, size=(18, 3)),
        "sw": rows((N, 25)).astype(np.float32),
        "jreg": rows((25, N)).astype(np.float32),
        "STATIC_JOINT_NUM": 25,
        "STATIC_BONE_NUM": 20,
        "ROOT_JOINT_IDX": 0,
        "JOINT_PARENT_ID_DICT": dict(enumerate(PARENTS)),
        "JOINT_ID_NAME_DICT": dict(enumerate(JOINT_NAMES)),
    }


def params(seed: int = 1, batch: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "betas": rng.normal(size=(batch, 30)) * 100.0,
        "hand_pose": rng.normal(size=(batch, NUM_HAND_POSE)) * 0.3,
        "global_orient": rng.normal(size=(batch, 3)) * 0.5,
        "transl": rng.normal(size=(batch, 3)) * 0.1,
    }


@pytest.fixture
def data() -> dict:
    return make_dummy_piano_dict()


def reference(data: dict, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """The forward pass written out joint by joint, in millimetres as in the file."""
    f8 = lambda key: np.asarray(data[key], dtype=np.float64)  # noqa: E731
    batch = p["betas"].shape[0]
    n = p["betas"].shape[1]
    shaped = f8("shape_mean")[None] + (p["betas"] @ f8("shape_basis")[:n]).reshape(batch, N, 3)
    rest = np.einsum("jv,bvc->bjc", f8("jreg"), shaped)
    rotating = [j for j, name in enumerate(JOINT_NAMES) if not name.endswith("_end")]
    pose = np.concatenate([p["global_orient"], p["hand_pose"]], axis=1).reshape(batch, 20, 3)
    rotations = np.tile(np.eye(3), (batch, 25, 1, 1))
    rotations[:, rotating] = axis_angle_to_matrix(pose)
    world_r, world_t = [None] * 25, [None] * 25
    for j, parent in enumerate(PARENTS):
        if parent < 0:
            world_r[j], world_t[j] = rotations[:, j], rest[:, j]
        else:
            world_r[j] = world_r[parent] @ rotations[:, j]
            offset = rest[:, j] - rest[:, parent]
            world_t[j] = np.einsum("bij,bj->bi", world_r[parent], offset) + world_t[parent]
    vertices = np.zeros_like(shaped)
    for j in range(25):
        local = shaped - rest[:, j : j + 1]
        moved = np.einsum("bij,bvj->bvi", world_r[j], local) + world_t[j][:, None]
        vertices += f8("sw")[None, :, j, None] * moved
    shift = p["transl"][:, None]
    return vertices * 1e-3 + shift, np.stack(world_t, axis=1) * 1e-3 + shift


def test_forward_matches_reference(data):
    model = PIANO.from_dict(data)
    p = params()
    out = model(**p)
    vertices, joints = reference(data, p)
    np.testing.assert_allclose(out.vertices, vertices, atol=1e-10)
    np.testing.assert_allclose(out.joints, joints, atol=1e-10)
    np.testing.assert_array_equal(out.faces, data["faces"])
    np.testing.assert_allclose(
        out.full_pose, np.concatenate([p["global_orient"], p["hand_pose"]], axis=1)
    )
    assert model.num_vertices == N and model.num_betas == N_BETAS
    assert model.joint_names == JOINT_NAMES and model.info.license == "Unknown"


def test_defaults_and_shapes(data):
    model = PIANO.from_dict(data)
    out = model()
    assert out.vertices.shape == (1, N, 3) and out.joints.shape == (1, 25, 3)
    np.testing.assert_allclose(out.vertices[0], np.asarray(data["shape_mean"]) * 1e-3, atol=1e-9)
    few = model(betas=np.array([100.0, -50.0]))  # fewer coefficients: the rest are zero
    full = model(betas=np.r_[100.0, -50.0, np.zeros(N_BETAS - 2)])
    np.testing.assert_allclose(few.vertices, full.vertices, atol=1e-12)
    with pytest.raises(ValueError, match="betas"):
        model(betas=np.zeros(N_BETAS + 1))
    with pytest.raises(ValueError, match="hand_pose"):
        model(hand_pose=np.zeros(45))
    with pytest.raises(ValueError, match="side"):
        PIANO.from_dict(data, side="both")


def test_left_is_the_mirror_image(data):
    right, left = PIANO.from_dict(data), PIANO.from_dict(data, side="left")
    p = params()
    p["global_orient"] = np.zeros((2, 3))
    p["transl"] = np.zeros((2, 3))
    a, b = right(**p), left(**p)
    np.testing.assert_allclose(b.vertices, a.vertices * MIRROR, atol=1e-12)
    np.testing.assert_allclose(b.joints, a.joints * MIRROR, atol=1e-12)
    np.testing.assert_array_equal(b.faces, a.faces[:, ::-1])


def test_rotation_formats(data):
    model = PIANO.from_dict(data)
    p = params()
    matrices = {
        **p,
        "hand_pose": axis_angle_to_matrix(p["hand_pose"].reshape(2, 19, 3)),
        "global_orient": axis_angle_to_matrix(p["global_orient"]),
    }
    out = model(**matrices, pose_format="matrix")
    np.testing.assert_allclose(out.vertices, model(**p).vertices, atol=1e-10)
    assert out.full_pose is None


def test_loads_from_the_official_layout(tmp_path, data):
    folder = tmp_path / "piano" / "piano_model"
    folder.mkdir(parents=True)
    with open(folder / "PIANO_RIGHT_dict.pkl", "wb") as f:
        pickle.dump(data, f, protocol=4)
    model = load_model("piano", side="left", model_dir=tmp_path)
    assert model.side == "left" and model.num_vertices == N


def test_real_model():
    root = real_model_dir_or_skip("piano/piano_model/PIANO_RIGHT_dict.pkl")
    model = PIANO(model_dir=root)
    assert model.num_vertices == 3345 and model.faces.shape == (6610, 3)
    out = model()
    size = out.vertices[0].max(axis=0) - out.vertices[0].min(axis=0)
    assert 0.1 < size.max() < 0.25  # a hand, in metres
    np.testing.assert_allclose(model.weights.sum(axis=1), 1.0, atol=1e-5)
