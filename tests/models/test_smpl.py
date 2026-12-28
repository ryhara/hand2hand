from __future__ import annotations

import numpy as np
import pytest

from hand2hand.models.smpl import JOINT_NAMES, SMPL
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]


def make_dummy_smpl_dict(seed: int = 0, n_verts: int = 100) -> dict:
    """Random SMPL-shaped data with the official kinematic tree (no real model data)."""
    rng = np.random.default_rng(seed)
    n_joints = len(PARENTS)
    kintree = np.array([[2**32 - 1] + PARENTS[1:], list(range(n_joints))], dtype=np.int64)
    weights = rng.random((n_verts, n_joints)) ** 8
    weights /= weights.sum(axis=1, keepdims=True)
    j_reg = rng.random((n_joints, n_verts))
    j_reg /= j_reg.sum(axis=1, keepdims=True)
    return {
        "v_template": rng.normal(size=(n_verts, 3)) * 0.3,
        "shapedirs": rng.normal(size=(n_verts, 3, 10)) * 1e-2,
        "posedirs": rng.normal(size=(n_verts, 3, 207)) * 1e-3,
        "J_regressor": j_reg,
        "weights": weights,
        "f": rng.integers(0, n_verts, size=(150, 3)).astype(np.uint32),
        "kintree_table": kintree,
    }


def test_zero_pose_returns_template():
    data = make_dummy_smpl_dict()
    model = SMPL.from_dict(data, gender="neutral")
    assert model.parents.tolist() == PARENTS and len(JOINT_NAMES) == 24
    out = model()
    np.testing.assert_allclose(out.vertices[0], data["v_template"], atol=1e-12)


def test_pose_and_batch():
    model = SMPL.from_dict(make_dummy_smpl_dict())
    out = model(body_pose=0.2 * np.ones((2, 69)), betas=np.ones(10), transl=[0, 1, 0])
    assert out.vertices.shape == (2, 100, 3) and out.joints.shape == (2, 24, 3)
    np.testing.assert_allclose(out.joints[0, 0], model(betas=np.ones(10)).joints[0, 0] + [0, 1, 0])
    with pytest.raises(ValueError):
        model(body_pose=np.zeros(63))


def test_wrong_joint_count_is_rejected():
    from tests.models.test_smplh import make_dummy_smplh_dict

    with pytest.raises(ValueError, match="24 joints"):
        SMPL.from_dict(make_dummy_smplh_dict())


def test_finds_official_file_names(tmp_path):
    import pickle

    d = tmp_path / "SMPL_python_v.1.1.0" / "smpl" / "models"
    d.mkdir(parents=True)
    for name in ("basicmodel_m_lbs_10_207_0_v1.1.0.pkl", "SMPL_FEMALE.pkl"):
        with open(d / name, "wb") as f:
            pickle.dump(make_dummy_smpl_dict(), f, protocol=2)
    assert SMPL("male", model_dir=tmp_path).path.name.startswith("basicmodel_m")
    assert SMPL("female", model_dir=tmp_path).path.name == "SMPL_FEMALE.pkl"
    with pytest.raises(ModelNotFoundError, match="smpl.is.tue.mpg.de"):
        SMPL("neutral", model_dir=tmp_path)


def test_real_model():
    model_dir = real_model_dir_or_skip("SMPL_python_v.1.1.0")
    try:
        model = SMPL("neutral", model_dir=model_dir)
    except ModelNotFoundError:
        pytest.skip("SMPL neutral model not found")
    out = model()
    assert out.vertices.shape == (1, 6890, 3) and out.joints.shape == (1, 24, 3)


def test_loads_protocol_0_pickle_with_sparse_regressor(tmp_path):
    import pickle

    import scipy.sparse

    data = make_dummy_smpl_dict()
    pickled = dict(data, J_regressor=scipy.sparse.csc_matrix(data["J_regressor"]))
    path = tmp_path / "SMPL_NEUTRAL.pkl"
    with open(path, "wb") as f:
        pickle.dump(pickled, f, protocol=0)
    model = SMPL("neutral", model_dir=path)
    np.testing.assert_allclose(model.J_regressor, data["J_regressor"])
    np.testing.assert_allclose(model().vertices[0], data["v_template"], atol=1e-12)


def test_real_model_matches_template():
    from hand2hand.io.legacy_pickle import load_legacy_pickle

    model_dir = real_model_dir_or_skip("SMPL_python_v.1.1.0")
    model = SMPL("female", model_dir=model_dir)
    raw = load_legacy_pickle(model.path)
    out = model()
    np.testing.assert_allclose(out.vertices[0], raw["v_template"], atol=1e-12)
    np.testing.assert_allclose(out.joints[0], raw["J"], atol=1e-9)


def test_extra_joints_are_vertices():
    model = SMPL.from_dict(make_dummy_smpl_dict())
    with pytest.raises(ValueError, match="extra_joints"):
        model(extra_joints=True)  # the vertex numbers are those of the real mesh
    model.extra_joint_vertices = tuple(range(40, 61))
    rng = np.random.default_rng(0)
    params = {"body_pose": rng.normal(size=(2, 69)) * 0.2, "transl": rng.normal(size=(2, 3))}
    out = model(**params, extra_joints=True)
    assert out.joints.shape == (2, 24 + 21, 3) and len(model.extra_joint_names) == 21
    np.testing.assert_allclose(out.joints[:, :24], model(**params).joints)
    np.testing.assert_allclose(out.joints[:, 24:], out.vertices[:, 40:61])


def test_real_extra_joints_are_where_they_should_be():
    root = real_model_dir_or_skip("SMPL_python_v.1.1.0/smpl/models")
    model = SMPL(model_dir=root)
    out = model(extra_joints=True)
    at = dict(zip(model.joint_names + model.extra_joint_names, out.joints[0]))
    assert at["nose"][2] > at["head"][2] + 0.05  # in front of the head joint
    assert at["left_heel"][1] < at["left_ankle"][1]  # below the ankle
    assert at["right_big_toe"][2] > at["right_heel"][2] + 0.1  # toes ahead of the heel
