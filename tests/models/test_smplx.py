from __future__ import annotations

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix
from hand2hand.models.smplx import JOINT_NAMES, SMPLX
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

# SMPL-X kinematic tree: 22 body joints, jaw and eyes (children of the head), then
# 15 left-hand and 15 right-hand joints.
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15]
for _wrist in (20, 21):
    for _finger in range(5):
        _base = len(PARENTS)
        PARENTS += [_wrist, _base, _base + 1]


def make_dummy_smplx_arrays(seed: int = 0, n_verts: int = 150) -> dict:
    """Random SMPL-X-shaped arrays, as stored in the official .npz (no real model data)."""
    rng = np.random.default_rng(seed)
    n_joints = len(PARENTS)
    kintree = np.array([[2**32 - 1] + PARENTS[1:], list(range(n_joints))], dtype=np.int64)
    weights = rng.random((n_verts, n_joints)) ** 8
    weights /= weights.sum(axis=1, keepdims=True)
    j_reg = rng.random((n_joints, n_verts))
    j_reg /= j_reg.sum(axis=1, keepdims=True)
    return {
        "v_template": (rng.normal(size=(n_verts, 3)) * 0.3).astype(np.float32),
        "shapedirs": rng.normal(size=(n_verts, 3, 400)) * 1e-2,
        "posedirs": (rng.normal(size=(n_verts, 3, 9 * (n_joints - 1))) * 1e-3).astype(np.float32),
        "J_regressor": np.asfortranarray(j_reg.astype(np.float32)),  # Fortran order, as official
        "weights": weights.astype(np.float32),
        "f": rng.integers(0, n_verts, size=(250, 3)).astype(np.uint32),
        "kintree_table": kintree,
        "hands_componentsl": np.linalg.qr(rng.normal(size=(45, 45)))[0].astype(np.float32),
        "hands_componentsr": np.linalg.qr(rng.normal(size=(45, 45)))[0].astype(np.float32),
        "hands_meanl": (rng.normal(size=45) * 0.1).astype(np.float32),
        "hands_meanr": (rng.normal(size=45) * 0.1).astype(np.float32),
        # Face landmarks: a triangle and barycentric coordinates each; the contour has
        # one row per degree of head turn (0..39 one way, then 1..39 the other way).
        "lmk_faces_idx": rng.integers(0, 250, size=51),
        "lmk_bary_coords": rng.dirichlet(np.ones(3), size=51),
        "dynamic_lmk_faces_idx": rng.integers(0, 250, size=(79, 17)),
        "dynamic_lmk_bary_coords": rng.dirichlet(np.ones(3), size=(79, 17)),
    }


def write_dummy_smplx(model_root, gender: str = "neutral", seed: int = 0) -> dict:
    arrays = make_dummy_smplx_arrays(seed)
    (model_root / "smplx").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(model_root / "smplx" / f"SMPLX_{gender.upper()}.npz", **arrays)
    return arrays


def test_load_and_zero_pose(tmp_path):
    arrays = write_dummy_smplx(tmp_path)
    model = SMPLX(model_dir=tmp_path)
    assert model.parents.tolist() == PARENTS and len(JOINT_NAMES) == 55
    assert model.num_shape_components == 300 and model.num_expression_components == 100
    out = model(flat_hand_mean=True)
    np.testing.assert_allclose(out.vertices[0], arrays["v_template"], atol=1e-6)


def test_expression_uses_components_after_shape(tmp_path):
    arrays = write_dummy_smplx(tmp_path)
    model = SMPLX(model_dir=tmp_path)
    expr = np.zeros(5)
    expr[2] = 1.0
    out = model(expression=expr, flat_hand_mean=True)
    np.testing.assert_allclose(
        out.vertices[0] - arrays["v_template"], arrays["shapedirs"][:, :, 302], atol=1e-6
    )
    with pytest.raises(ValueError):
        model(expression=np.zeros(101))


def test_hand_pca_and_mean(tmp_path):
    arrays = write_dummy_smplx(tmp_path)
    model = SMPLX(model_dir=tmp_path)
    coeffs = np.linspace(-1, 1, 6)
    comps, mean = (arrays[k].astype(np.float64) for k in ("hands_componentsr", "hands_meanr"))
    full = coeffs @ comps[:6] + mean
    a = model(right_hand_pose=coeffs, use_pca=True)
    # The mean is added to both hands (the left one is at its mean pose here).
    left_mean = arrays["hands_meanl"].astype(np.float64)
    b = model(right_hand_pose=full, left_hand_pose=left_mean, flat_hand_mean=True)
    np.testing.assert_allclose(a.vertices, b.vertices, atol=1e-10)


def test_missing_model_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="smpl-x.is.tue.mpg.de"):
        SMPLX(model_dir=tmp_path)


def test_real_model():
    model_dir = real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    out = SMPLX("neutral", model_dir=model_dir)()
    assert out.vertices.shape == (1, 10475, 3) and out.joints.shape == (1, 55, 3)
    height = out.vertices[0, :, 1].max() - out.vertices[0, :, 1].min()
    assert 1.5 < height < 2.0


def test_extra_joints_and_face_landmarks():
    arrays = make_dummy_smplx_arrays()
    model = SMPLX.from_dict(arrays)
    model.extra_joint_vertices = tuple(range(3, 24))  # the real ones need the real mesh
    rng = np.random.default_rng(0)
    params = {"body_pose": rng.normal(size=(2, 63)) * 0.2, "transl": rng.normal(size=(2, 3))}
    base = model(**params)
    out = model(**params, extra_joints=True, face_landmarks=True)
    assert out.joints.shape == (2, 55 + 21 + 51, 3)
    assert len(model.extra_joint_names) == 21 and len(model.face_landmark_names) == 51
    np.testing.assert_allclose(out.joints[:, :55], base.joints)
    np.testing.assert_allclose(out.joints[:, 55:76], base.vertices[:, 3:24])
    corners = base.vertices[:, arrays["f"].astype(np.int64)[arrays["lmk_faces_idx"]]]
    expected = np.einsum("blkc,lk->blc", corners, arrays["lmk_bary_coords"])
    np.testing.assert_allclose(out.joints[:, 76:], expected)


def test_extra_joints_need_the_real_mesh():
    with pytest.raises(ValueError, match="extra_joints"):
        SMPLX.from_dict(make_dummy_smplx_arrays())(extra_joints=True)


def test_face_contour_follows_the_head_turn():
    arrays = make_dummy_smplx_arrays()
    model = SMPLX.from_dict(arrays)
    # Turn about the vertical axis by whole degrees (not at .5, where rounding decides).
    degrees = np.array([0.0, 10.2, 38.6, 50.0, -10.2, -38.6, -50.0])
    turns = np.stack([np.zeros(7), -np.radians(degrees), np.zeros(7)], axis=1)
    rows = model._contour_rows(axis_angle_to_matrix(turns))
    assert rows.tolist() == [0, 10, 39, 39, 49, 78, 78]

    # The turn of the neck in world space counts: here it comes from the pelvis.
    out = model(global_orient=turns, face_contour=True)
    assert out.joints.shape == (7, 55 + 17, 3) and len(model.face_contour_names) == 17
    faces = arrays["f"].astype(np.int64)
    for b, row in enumerate(rows):
        corners = out.vertices[b, faces[arrays["dynamic_lmk_faces_idx"][row]]]
        expected = np.einsum("lkc,lk->lc", corners, arrays["dynamic_lmk_bary_coords"][row])
        np.testing.assert_allclose(out.joints[b, 55:], expected)


def test_real_extra_joints_are_where_they_should_be():
    root = real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    model = SMPLX(model_dir=root)
    out = model(extra_joints=True, face_landmarks=True, face_contour=True)
    names = (
        model.joint_names
        + model.extra_joint_names
        + model.face_landmark_names
        + model.face_contour_names
    )
    assert out.joints.shape == (1, 144, 3) and len(set(names)) == 144
    at = {name: out.joints[0, k] for k, name in enumerate(names)}
    assert at["nose"][2] > at["head"][2] + 0.05  # in front of the head joint
    assert at["left_big_toe"][1] < at["left_ankle"][1]  # below the ankle
    assert np.linalg.norm(at["left_index4"] - at["left_index3"]) < 0.04  # at the fingertip
    assert at["face8"][1] < at["face30"][1]  # chin below the nose tip
