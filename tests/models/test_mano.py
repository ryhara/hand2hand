from __future__ import annotations

import pickle

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix
from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.models.mano import MANO
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip


def make_dummy_mano_dict(seed: int = 0, n_verts: int = 50) -> dict:
    """Random MANO-shaped data with the official kinematic tree (no real model data)."""
    rng = np.random.default_rng(seed)
    parents = [0, 0, 1, 2, 0, 4, 5, 0, 7, 8, 0, 10, 11, 0, 13, 14]
    kintree = np.array([[2**32 - 1] + parents[1:], list(range(16))], dtype=np.int64)
    weights = rng.random((n_verts, 16))
    weights /= weights.sum(axis=1, keepdims=True)
    j_reg = rng.random((16, n_verts))
    j_reg /= j_reg.sum(axis=1, keepdims=True)
    return {
        "v_template": rng.normal(size=(n_verts, 3)) * 0.05,
        "shapedirs": rng.normal(size=(n_verts, 3, 10)) * 1e-3,
        "posedirs": rng.normal(size=(n_verts, 3, 135)) * 1e-3,
        "J_regressor": j_reg,
        "weights": weights,
        "f": rng.integers(0, n_verts, size=(20, 3)).astype(np.uint32),
        "kintree_table": kintree,
        "hands_components": np.linalg.qr(rng.normal(size=(45, 45)))[0],
        "hands_mean": rng.normal(size=45) * 0.1,
    }


@pytest.fixture
def dummy_mano_dict() -> dict:
    return make_dummy_mano_dict()


@pytest.fixture
def real_model_dir():
    return real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")


def test_axis_angle_to_matrix_is_rotation():
    aa = np.random.default_rng(0).normal(size=(8, 3))
    rot = axis_angle_to_matrix(aa)
    np.testing.assert_allclose(
        rot @ np.swapaxes(rot, -1, -2), np.broadcast_to(np.eye(3), rot.shape), atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)
    np.testing.assert_allclose(axis_angle_to_matrix(np.zeros(3)), np.eye(3))


def test_zero_pose_returns_template(dummy_mano_dict):
    model = MANO.from_dict(dummy_mano_dict)
    out = model(flat_hand_mean=True)
    np.testing.assert_allclose(out.vertices[0], dummy_mano_dict["v_template"], atol=1e-12)
    np.testing.assert_allclose(
        out.joints[0], dummy_mano_dict["J_regressor"] @ dummy_mano_dict["v_template"], atol=1e-12
    )


def test_betas_are_linear_at_zero_pose(dummy_mano_dict):
    model = MANO.from_dict(dummy_mano_dict)
    betas = np.random.default_rng(1).normal(size=10)
    out = model(betas=betas, flat_hand_mean=True)
    expected = dummy_mano_dict["v_template"] + dummy_mano_dict["shapedirs"] @ betas
    np.testing.assert_allclose(out.vertices[0], expected, atol=1e-12)


def test_global_orient_rotates_about_root(dummy_mano_dict):
    model = MANO.from_dict(dummy_mano_dict)
    aa = np.array([0.3, -0.5, 0.8])
    rest = model(flat_hand_mean=True)
    rotated = model(global_orient=aa, flat_hand_mean=True)
    root = rest.joints[0, 0]
    expected = (rest.vertices[0] - root) @ axis_angle_to_matrix(aa).T + root
    np.testing.assert_allclose(rotated.vertices[0], expected, atol=1e-12)


def test_transl_and_batch(dummy_mano_dict):
    model = MANO.from_dict(dummy_mano_dict)
    rng = np.random.default_rng(2)
    pose = rng.normal(size=(4, 45)) * 0.3
    transl = rng.normal(size=(4, 3))
    out = model(hand_pose=pose, transl=transl)
    assert out.vertices.shape == (4, dummy_mano_dict["v_template"].shape[0], 3)
    for i in range(4):
        single = model(hand_pose=pose[i])
        np.testing.assert_allclose(out.vertices[i], single.vertices[0] + transl[i], atol=1e-12)


def test_pca_matches_full_pose(dummy_mano_dict):
    model = MANO.from_dict(dummy_mano_dict)
    coeffs = np.random.default_rng(3).normal(size=6)
    full = coeffs @ dummy_mano_dict["hands_components"][:6]
    np.testing.assert_allclose(
        model(hand_pose=coeffs, use_pca=True).vertices, model(hand_pose=full).vertices
    )


def test_missing_model_has_helpful_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="mano.is.tue.mpg.de"):
        MANO("right", model_dir=tmp_path)


def test_restricted_unpickler_rejects_unknown_globals(tmp_path):
    path = tmp_path / "evil.pkl"
    path.write_bytes(pickle.dumps({"x": pickle.Pickler}, protocol=2))
    with pytest.raises(pickle.UnpicklingError, match="Refusing"):
        load_legacy_pickle(path)


def test_real_model_loads(real_model_dir):
    for side in ("right", "left"):
        model = MANO(side, model_dir=real_model_dir)
        assert model.v_template.shape == (778, 3)
        assert model.faces.shape == (1538, 3)
        assert model.shapedirs.shape == (778, 3, 10)
        out = model(flat_hand_mean=True)
        np.testing.assert_allclose(out.vertices[0], model.v_template, atol=1e-12)


def test_real_left_is_mirror_of_right(real_model_dir):
    right = MANO("right", model_dir=real_model_dir)
    left = MANO("left", model_dir=real_model_dir)
    mirror = np.array([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(left.v_template, right.v_template * mirror, atol=1e-6)
    np.testing.assert_allclose(left.shapedirs, right.shapedirs * mirror[None, :, None], atol=1e-5)


@pytest.mark.parametrize("protocol", [2, pickle.HIGHEST_PROTOCOL])
def test_load_from_file(tmp_path, dummy_mano_dict, protocol):
    path = tmp_path / "MANO_RIGHT.pkl"
    with open(path, "wb") as f:
        pickle.dump(dummy_mano_dict, f, protocol=protocol)
    for model_dir in (path, tmp_path):
        model = MANO("right", model_dir=model_dir)
        np.testing.assert_allclose(model.v_template, dummy_mano_dict["v_template"])


def test_fingertips(dummy_mano_dict):
    model = MANO.from_dict(dummy_mano_dict)
    out = model(hand_pose=np.full(45, 0.2), fingertips=True)
    assert out.joints.shape == (1, 21, 3)
    np.testing.assert_allclose(
        out.joints[0, 16:], out.vertices[0, list(model.fingertip_vertex_ids)]
    )
    np.testing.assert_allclose(out.joints[0, :16], model(hand_pose=np.full(45, 0.2)).joints[0])


def test_real_fingertips_are_at_the_finger_ends(real_model_dir):
    model = MANO("right", model_dir=real_model_dir)
    out = model(flat_hand_mean=True, fingertips=True)
    joints = out.joints[0]
    for tip, parent in zip(range(16, 21), (3, 6, 9, 12, 15)):
        bone = joints[parent] - joints[model.parents[parent]]
        # The tip continues the last bone, a little beyond the last joint.
        assert np.dot(joints[tip] - joints[parent], bone) > 0
        assert 0.005 < np.linalg.norm(joints[tip] - joints[parent]) < 0.04


def test_fingertip_conventions(dummy_mano_dict, real_model_dir):
    dummy = MANO.from_dict(dummy_mano_dict)
    assert dummy.fingertip_vertex_ids == dummy.fingertip_vertices("model")
    with pytest.raises(ValueError, match="MANO mesh"):
        dummy(fingertips="smplx")
    with pytest.raises(ValueError, match="fingertips must be"):
        dummy(fingertips="nope")

    right, left = MANO("right", model_dir=real_model_dir), MANO("left", model_dir=real_model_dir)
    # index, middle, pinky, ring, thumb
    assert (
        right.fingertip_vertex_ids == right.fingertip_vertices("smplx") == (320, 443, 671, 554, 744)
    )
    assert right.fingertip_vertices("manopth") == (317, 444, 673, 556, 745)
    assert left.fingertip_vertices("manopth") == (317, 445, 673, 556, 745)
    base = right(flat_hand_mean=True, fingertips=True).joints[0, 16:]
    for convention in ("manopth", "model"):
        tips = right(flat_hand_mean=True, fingertips=convention).joints[0, 16:]
        distance = np.linalg.norm(tips - base, axis=1)
        assert distance.max() < 0.006  # the conventions are a few millimetres apart
