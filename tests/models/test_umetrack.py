from __future__ import annotations

import json

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix
from hand2hand.models.registry import load_model
from hand2hand.models.umetrack import NUM_FINGER_JOINTS, UmeTrack
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

MIRROR = np.array([-1.0, 1.0, 1.0])


def make_dummy_umetrack_dict(seed: int = 0, n_verts: int = 60) -> dict:
    """Random data in the layout of ``generic_hand_model.json`` (millimetres, no real data)."""
    rng = np.random.default_rng(seed)
    parents, frames, first_child, next_sibling = [], [], [], []
    for f in range(5):
        base = 4 * f
        parents += [255, base, base + 1, base + 2]
        frames += [255, 2 + 3 * f, 3 + 3 * f, 4 + 3 * f]
        first_child += [base + 1, base + 2, base + 3, 255]
        next_sibling += [base + 4 if f < 4 else 20, 255, 255, 255]
    parents += [255, 20]  # the two wrist joints (unused by the skinning)
    frames += [255, 0]
    first_child += [21, 255]
    next_sibling += [255, 255]
    axes = rng.normal(size=(22, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    positions = rng.normal(size=(22, 3)) * 40.0
    positions[20:] = 0.0
    weights = rng.random((n_verts, 17)) * (rng.random((n_verts, 17)) < 0.3)
    weights[:, 1] += 1e-3
    weights /= weights.sum(axis=1, keepdims=True)
    indices = rng.integers(0, 17, size=(21, 3))
    lm_weights = rng.random((21, 3))
    lm_weights /= lm_weights.sum(axis=1, keepdims=True)
    return {
        "joint_rotation_axes": axes.tolist(),
        "joint_rest_positions": positions.tolist(),
        "joint_frame_index": frames,
        "joint_parent": parents,
        "joint_first_child": first_child,
        "joint_next_sibling": next_sibling,
        "landmark_rest_positions": (rng.normal(size=(21, 3)) * 60.0).tolist(),
        "landmark_rest_bone_weights": lm_weights.tolist(),
        "landmark_rest_bone_indices": indices.tolist(),
        "hand_scale": 1.0,
        "mesh_vertices": (rng.normal(size=(n_verts, 3)) * 50.0).tolist(),
        "mesh_triangles": rng.integers(0, n_verts, size=(30, 3)).tolist(),
        "dense_bone_weights": weights.tolist(),
        "joint_limits": [[-0.5, 1.5]] * 22,
    }


@pytest.fixture
def data() -> dict:
    return make_dummy_umetrack_dict()


def angles(seed: int = 1, batch: int | None = None) -> np.ndarray:
    shape = (NUM_FINGER_JOINTS,) if batch is None else (batch, NUM_FINGER_JOINTS)
    return np.random.default_rng(seed).uniform(-0.8, 0.8, size=shape)


@pytest.mark.parametrize("side", ["left", "right"])
def test_zero_pose_returns_template_in_metres(data, side):
    model = UmeTrack.from_dict(data, side=side)
    out = model()
    sign = MIRROR if side == "right" else 1.0
    verts = np.array(data["mesh_vertices"]) * 1e-3 * sign
    np.testing.assert_allclose(out.vertices[0], verts, atol=1e-12)
    lm = np.array(data["landmark_rest_positions"]) * 1e-3 * sign
    np.testing.assert_allclose(out.joints[0], lm, atol=1e-12)


def test_right_hand_is_mirror_of_left(data):
    left = UmeTrack.from_dict(data, side="left")(joint_angles=angles())
    right = UmeTrack.from_dict(data, side="right")(joint_angles=angles())
    np.testing.assert_allclose(right.vertices, left.vertices * MIRROR, atol=1e-12)
    np.testing.assert_allclose(right.joints, left.joints * MIRROR, atol=1e-12)
    np.testing.assert_array_equal(right.faces, left.faces[:, ::-1])


def test_joint_rotates_about_its_rest_position(data):
    """A point at the rest position of a joint is not moved by that joint's own angle."""
    model = UmeTrack.from_dict(data, side="left")
    j = 6  # index finger, second joint (frame 6)
    a = np.zeros(NUM_FINGER_JOINTS)
    a[j] = 1.0
    frames = model.frame_transforms(a[None], np.eye(4)[None], np.ones(1))
    centre = model.rest_joints[j]
    frame = frames[0, model.joint_frames[j]]
    moved = frame[:3, :3] @ centre + frame[:3, 3]
    np.testing.assert_allclose(moved, centre, atol=1e-12)
    # Other fingers are not affected.
    np.testing.assert_allclose(frames[0, 2:5], np.broadcast_to(np.eye(4), (3, 4, 4)), atol=1e-12)


def test_global_transform_and_scale(data):
    model = UmeTrack.from_dict(data, side="right")
    a = angles()
    base = model(joint_angles=a)
    aa, t = np.array([0.3, -0.5, 0.8]), np.array([0.1, -0.2, 0.3])
    moved = model(joint_angles=a, global_orient=aa, transl=t, hand_scale=1.3)
    expected = 1.3 * base.vertices[0] @ axis_angle_to_matrix(aa).T + t
    np.testing.assert_allclose(moved.vertices[0], expected, atol=1e-12)

    wrist = np.eye(4)
    wrist[:3, :3], wrist[:3, 3] = axis_angle_to_matrix(aa), t
    same = model(joint_angles=a, wrist_transform=wrist, hand_scale=1.3)
    np.testing.assert_allclose(same.vertices, moved.vertices, atol=1e-12)
    with pytest.raises(ValueError):
        model(wrist_transform=wrist, transl=t)


def test_batch_and_official_22_angles(data):
    model = UmeTrack.from_dict(data)
    a = angles(batch=3)
    out = model(joint_angles=a, hand_scale=[1.0, 0.9, 1.1])
    assert out.vertices.shape == (3, 60, 3) and out.joints.shape == (3, 21, 3)
    single = model(joint_angles=a[1], hand_scale=0.9)
    np.testing.assert_allclose(out.vertices[1], single.vertices[0], atol=1e-12)
    a22 = np.concatenate([a, np.ones((3, 2))], axis=1)
    padded = model(joint_angles=a22, hand_scale=[1.0, 0.9, 1.1])
    np.testing.assert_allclose(padded.vertices, out.vertices, atol=1e-12)
    with pytest.raises(ValueError):
        model(joint_angles=np.zeros(5))


def test_file_lookup(tmp_path, data):
    root = tmp_path / "models"
    (root / "UmeTrack" / "dataset").mkdir(parents=True)
    (root / "UmeTrack" / "dataset" / "generic_hand_model.json").write_text(json.dumps(data))
    model = load_model("umetrack", side="left", model_dir=root)
    assert model.num_vertices == 60
    with pytest.raises(ModelNotFoundError, match="github.com/facebookresearch/UmeTrack"):
        UmeTrack(model_dir=tmp_path / "empty")


def test_real_model():
    root = real_model_dir_or_skip("umetrack/generic_hand_model.json")
    for side in ("left", "right"):
        model = UmeTrack(side=side, model_dir=root)
        out = model()
        assert out.vertices.shape == (1, 788, 3) and out.faces.shape == (1544, 3)
        np.testing.assert_allclose(out.joints[0, 5], 0.0, atol=1e-12)  # wrist at the origin
        np.testing.assert_allclose(model.weights.sum(axis=1), 1.0, atol=1e-6)
        # Hand length (wrist to middle fingertip) of an adult hand, in metres.
        assert 0.15 < np.linalg.norm(out.joints[0, 2]) < 0.22
