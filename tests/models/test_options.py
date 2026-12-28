"""Options shared by the MANO and SMPL-family models: rotation-matrix input, ``full_pose``,
the kid template and joint lookup."""

from __future__ import annotations

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix, matrix_to_rot6d, rot6d_to_matrix
from hand2hand.models.mano import MANO
from hand2hand.models.smpl import SMPL
from hand2hand.models.smplx import SMPLX
from tests.models.test_mano import make_dummy_mano_dict
from tests.models.test_smpl import make_dummy_smpl_dict
from tests.models.test_smplx import make_dummy_smplx_arrays

SMPLX_POSES = {
    "body_pose": 63, "left_hand_pose": 45, "right_hand_pose": 45,
    "jaw_pose": 3, "leye_pose": 3, "reye_pose": 3, "global_orient": 3,
}  # fmt: skip
CASES = {
    "mano": (lambda: MANO.from_dict(make_dummy_mano_dict()), {"hand_pose": 45, "global_orient": 3}),
    "smpl": (lambda: SMPL.from_dict(make_dummy_smpl_dict()), {"body_pose": 69, "global_orient": 3}),
    "smplx": (lambda: SMPLX.from_dict(make_dummy_smplx_arrays()), SMPLX_POSES),
}


def random_poses(sizes: dict, batch: int = 2) -> dict:
    rng = np.random.default_rng(0)
    return {name: rng.normal(size=(batch, n)) * 0.3 for name, n in sizes.items()}


def as_matrices(poses: dict) -> dict:
    return {k: axis_angle_to_matrix(v.reshape(len(v), -1, 3)) for k, v in poses.items()}


@pytest.mark.parametrize("name", CASES)
def test_rotation_matrices_give_the_same_result(name):
    make, sizes = CASES[name]
    model, poses = make(), random_poses(sizes)
    betas = np.random.default_rng(1).normal(size=(2, 10))
    flat = {} if name == "smpl" else {"flat_hand_mean": True}  # matrices have no mean pose
    expected = model(betas=betas, **poses, **flat)
    out = model(betas=betas, **as_matrices(poses), pose_format="matrix")
    np.testing.assert_allclose(out.vertices, expected.vertices, atol=1e-12)
    np.testing.assert_allclose(out.joints, expected.joints, atol=1e-12)
    assert out.full_pose is None

    # A single (3, 3) root rotation and unbatched poses are accepted; missing ones are identity.
    single = {k: v[0] for k, v in as_matrices(poses).items()}
    one = model(betas=betas[0], **single, pose_format="matrix")
    np.testing.assert_allclose(one.vertices[0], expected.vertices[0], atol=1e-12)
    rest = model(pose_format="matrix")
    np.testing.assert_allclose(rest.vertices, model(**flat).vertices, atol=1e-12)


@pytest.mark.parametrize("name", CASES)
def test_rot6d_gives_the_same_result(name):
    make, sizes = CASES[name]
    model, poses = make(), random_poses(sizes)
    rot6d = {k: matrix_to_rot6d(v) for k, v in as_matrices(poses).items()}
    expected = model(**as_matrices(poses), pose_format="matrix")
    out = model(**rot6d, pose_format="rot6d")
    np.testing.assert_allclose(out.vertices, expected.vertices, atol=1e-12)
    flat = {k: v.reshape(len(v), -1) for k, v in rot6d.items()}  # (B, joints * 6)
    np.testing.assert_allclose(
        model(**flat, pose_format="rot6d").vertices, expected.vertices, atol=1e-12
    )


def test_rot6d_makes_rotations_from_any_two_vectors():
    rng = np.random.default_rng(0)
    rot = rot6d_to_matrix(rng.normal(size=(50, 6)))
    identity = np.tile(np.eye(3), (50, 1, 1))
    np.testing.assert_allclose(rot @ np.swapaxes(rot, -1, -2), identity, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)
    matrices = axis_angle_to_matrix(rng.normal(size=(20, 3)))
    np.testing.assert_allclose(rot6d_to_matrix(matrix_to_rot6d(matrices)), matrices, atol=1e-12)
    with pytest.raises(ValueError, match="6D rotations"):
        MANO.from_dict(make_dummy_mano_dict())(hand_pose=np.zeros((1, 15, 3)), pose_format="rot6d")


def test_rotation_matrices_are_checked():
    model = MANO.from_dict(make_dummy_mano_dict())
    with pytest.raises(ValueError, match="pose_format"):
        model(pose_format="quaternion")
    with pytest.raises(ValueError, match="rotation matrices"):
        model(hand_pose=np.zeros((1, 45)), pose_format="matrix")
    with pytest.raises(ValueError, match="use_pca"):
        model(hand_pose=np.zeros((1, 15, 3, 3)), pose_format="matrix", use_pca=True)


def test_full_pose_includes_the_mean_hand_pose():
    arrays = make_dummy_mano_dict()
    model, poses = MANO.from_dict(arrays), random_poses({"hand_pose": 45, "global_orient": 3})
    out = model(**poses)
    assert out.full_pose.shape == (2, 48)
    np.testing.assert_allclose(out.full_pose[:, :3], poses["global_orient"])
    np.testing.assert_allclose(out.full_pose[:, 3:], poses["hand_pose"] + arrays["hands_mean"])
    flat = model(**poses, flat_hand_mean=True)
    np.testing.assert_allclose(flat.full_pose[:, 3:], poses["hand_pose"])

    body = SMPLX.from_dict(make_dummy_smplx_arrays())(**random_poses(SMPLX_POSES))
    assert body.full_pose.shape == (2, 165)


def test_kid_template_adds_one_shape_direction():
    data = make_dummy_smpl_dict()
    template = data["v_template"] * 0.7 + [0.0, 0.1, 0.0]
    model = SMPL.from_dict(data, kid_template=template)
    base = model()
    np.testing.assert_allclose(model(kid=0.0).vertices, base.vertices)
    # At zero pose the vertices move linearly towards the centred kid template.
    direction = (template - template.mean(axis=0)) - data["v_template"]
    half = model(kid=[0.5, 1.0])
    np.testing.assert_allclose(half.vertices[0], base.vertices[0] + 0.5 * direction, atol=1e-12)
    np.testing.assert_allclose(half.vertices[1], base.vertices[0] + direction, atol=1e-12)

    with pytest.raises(ValueError, match="kid template"):
        SMPL.from_dict(data)(kid=0.5)
    with pytest.raises(ValueError, match="shape"):
        SMPL.from_dict(data, kid_template=template[:-1])


def test_kid_template_from_file(tmp_path):
    data = make_dummy_smpl_dict()
    np.save(tmp_path / "kid.npy", data["v_template"] * 0.7)
    model = SMPL.from_dict(data)
    model.set_kid_template(tmp_path / "kid.npy")
    assert not np.allclose(model(kid=1.0).vertices, model().vertices)


def test_joint_indices():
    mano = MANO.from_dict(make_dummy_mano_dict())
    assert mano.joint_indices(["wrist", "thumb3"]) == [0, 15]
    assert mano.joint_indices(["thumb4"], fingertips=True) == [20]
    with pytest.raises(KeyError, match="thumb4"):
        mano.joint_indices(["thumb4"])

    smplx = SMPLX.from_dict(make_dummy_smplx_arrays())
    flags = {"extra_joints": True, "face_landmarks": True, "face_contour": True}
    names = smplx.output_joint_names(**flags)
    assert len(names) == len(set(names)) == 144
    assert smplx.joint_indices(["nose", "face17", "face0"], **flags) == [55, 76, 127]
    assert smplx.output_joint_names(face_contour=True)[55] == "face0"
