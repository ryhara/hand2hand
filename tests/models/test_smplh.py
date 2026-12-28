from __future__ import annotations

import numpy as np
import pytest

from hand2hand.models.smplh import JOINT_NAMES, SMPLH
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

# The SMPL+H kinematic tree: 22 body joints, then 15 left-hand and 15 right-hand joints.
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
for wrist in (20, 21):
    for _finger in range(5):
        base = len(PARENTS)
        PARENTS += [wrist, base, base + 1]


def make_dummy_smplh_dict(seed: int = 0, n_verts: int = 120) -> dict:
    """Random SMPL+H-shaped data with the official kinematic tree (no real model data)."""
    rng = np.random.default_rng(seed)
    n_joints = len(PARENTS)
    kintree = np.array([[2**32 - 1] + PARENTS[1:], list(range(n_joints))], dtype=np.int64)
    weights = rng.random((n_verts, n_joints)) ** 8  # mostly one dominant joint
    weights /= weights.sum(axis=1, keepdims=True)
    j_reg = rng.random((n_joints, n_verts))
    j_reg /= j_reg.sum(axis=1, keepdims=True)
    return {
        "v_template": rng.normal(size=(n_verts, 3)) * 0.3,
        "shapedirs": rng.normal(size=(n_verts, 3, 10)) * 1e-2,
        "posedirs": rng.normal(size=(n_verts, 3, 9 * (n_joints - 1))) * 1e-3,
        "J_regressor": j_reg,
        "weights": weights,
        "f": rng.integers(0, n_verts, size=(200, 3)).astype(np.uint32),
        "kintree_table": kintree,
    }


def test_joint_names_match_tree():
    assert len(JOINT_NAMES) == len(PARENTS) == 52
    model = SMPLH.from_dict(make_dummy_smplh_dict())
    assert model.parents.tolist() == PARENTS
    assert JOINT_NAMES[model.parents[JOINT_NAMES.index("right_index1")]] == "right_wrist"


def test_zero_pose_returns_template():
    data = make_dummy_smplh_dict()
    out = SMPLH.from_dict(data)()
    np.testing.assert_allclose(out.vertices[0], data["v_template"], atol=1e-12)
    np.testing.assert_allclose(out.joints[0], data["J_regressor"] @ data["v_template"], atol=1e-12)


def test_hand_pose_moves_only_that_hand():
    model = SMPLH.from_dict(make_dummy_smplh_dict())
    out = model(right_hand_pose=np.full(45, 0.3))
    rest = model()
    moved = np.abs(out.joints[0] - rest.joints[0]).max(axis=1) > 1e-12
    right = [i for i, n in enumerate(JOINT_NAMES) if n.startswith("right_") and n != "right_wrist"]
    assert set(np.nonzero(moved)[0]) <= set(right)


def test_batch_and_validation():
    model = SMPLH.from_dict(make_dummy_smplh_dict())
    out = model(body_pose=np.zeros((3, 63)), betas=np.ones(10))
    assert out.vertices.shape == (3, 120, 3) and out.joints.shape == (3, 52, 3)
    with pytest.raises(ValueError):
        model(body_pose=np.zeros(60))
    with pytest.raises(ValueError):
        SMPLH(gender="neutral")


def test_missing_model_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="mano.is.tue.mpg.de"):
        SMPLH(model_dir=tmp_path)


@pytest.mark.parametrize("gender", ["male", "female"])
def test_real_model(gender):
    model_dir = real_model_dir_or_skip(f"mano_v1_2/models/SMPLH_{gender}.pkl")
    out = SMPLH(gender, model_dir=model_dir)()
    assert out.vertices.shape == (1, 6890, 3) and out.joints.shape == (1, 52, 3)
    height = out.vertices[0, :, 1].max() - out.vertices[0, :, 1].min()
    assert 1.5 < height < 2.0
