from __future__ import annotations

import pickle
from collections import Counter

import numpy as np
import pytest

from hand2hand import load_model
from hand2hand.geometry import axis_angle_to_matrix, matrix_to_rot6d
from hand2hand.io.legacy_pickle import load_legacy_npy
from hand2hand.models.farm import FARM, WRIST_GAP, FARMArm, FARMLimb
from hand2hand.models.mano import MANO
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip
from tests.models.test_mano import make_dummy_mano_dict

N_THETA, N_Z = 9, 5


def make_dummy_farm_dict(seed: int = 0) -> dict:
    """Random data in the layout of ``arm_model_param_data.npy`` (no real data)."""
    rng = np.random.default_rng(seed)
    n = 3 + N_Z
    return {
        "pca_components": np.linalg.qr(rng.normal(size=(n, n)))[0].astype(np.float32),
        "pca_mean": (rng.normal(size=n) * 0.01).astype(np.float32),
        "scaler_scale": rng.uniform(0.002, 0.004, size=n).astype(np.float32),
        "scaler_mean": np.r_[0.02, 0.04, 0.25, np.full(N_Z, 0.01)].astype(np.float32),
        "arm_n_theta": N_THETA,
        "arm_n_z": N_Z,
    }


def write_dummy_farm(path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, data, allow_pickle=True)


@pytest.fixture
def data() -> dict:
    return make_dummy_farm_dict()


@pytest.fixture
def mano() -> dict:
    return make_dummy_mano_dict()


def arm_values(data: dict, shape: np.ndarray) -> np.ndarray:
    """The values of the forearm (radii, length, offsets), written as in the paper."""
    z = shape @ data["pca_components"][: len(shape)].astype(float) + data["pca_mean"]
    return z * data["scaler_scale"] + data["scaler_mean"]


def test_forearm_is_the_surface_of_revolution_of_its_values(data):
    shape = np.random.default_rng(1).normal(size=5)
    out = FARMArm.from_dict(data)(arm_shape=shape)
    r1, r2, length, *offsets = arm_values(data, shape)
    rings = out.vertices[0, :-2].reshape(N_THETA, N_Z, 3)
    along = np.linspace(0, 1, N_Z)
    radii = np.broadcast_to(r1 + (r2 - r1) * along + offsets, (N_THETA, N_Z))
    np.testing.assert_allclose(np.linalg.norm(rings[..., :2], axis=-1), radii, atol=1e-9)
    np.testing.assert_allclose(rings[..., 2], np.tile(along * length, (N_THETA, 1)), atol=1e-9)
    np.testing.assert_allclose(rings[0], rings[-1], atol=1e-12)  # the seam
    np.testing.assert_allclose(out.vertices[0, -2:], [[0, 0, length], [0, 0, 0]], atol=1e-9)
    expected = [[0, 0, length], [0, 0, length / 2], [0, 0, 0]]
    np.testing.assert_allclose(out.joints[0], expected, atol=1e-9)


def test_faces_close_the_forearm_and_point_outwards(data):
    out = FARMArm.from_dict(data)()
    v = out.vertices[0]
    a, b, c = (v[out.faces[:, k]] for k in range(3))
    assert np.einsum("fc,fc->f", a, np.cross(b, c)).sum() > 0
    # Closed, once the two columns at the seam are taken as one.
    faces = out.faces.copy()
    last = (faces >= (N_THETA - 1) * N_Z) & (faces < N_THETA * N_Z)
    faces[last] -= (N_THETA - 1) * N_Z
    edges = Counter((int(f[k]), int(f[(k + 1) % 3])) for f in faces for k in range(3))
    assert all(n == 1 and edges[(j, i)] == 1 for (i, j), n in edges.items())


def test_forearm_turns_about_its_wrist(data):
    model = FARMArm.from_dict(data)
    rng = np.random.default_rng(2)
    orient, transl = rng.normal(size=(2, 3)), rng.normal(size=(2, 3))
    rot = axis_angle_to_matrix(orient)
    out = model(global_orient=orient, transl=transl)
    rest = model().vertices[0]
    expected = np.einsum("bij,vj->bvi", rot, rest) + transl[:, None]
    np.testing.assert_allclose(out.vertices, expected, atol=1e-12)
    np.testing.assert_allclose(out.joints[:, 2], transl, atol=1e-12)
    for name, value in (("matrix", rot), ("rot6d", matrix_to_rot6d(rot))):
        other = model(global_orient=value, transl=transl, pose_format=name)
        np.testing.assert_allclose(other.vertices, expected, atol=1e-9)
    with pytest.raises(ValueError, match="arm_shape"):
        model(arm_shape=np.zeros(4 + N_Z))


@pytest.mark.parametrize("side", ["right", "left"])
def test_limb_is_the_hand_and_the_forearm(data, mano, side):
    rng = np.random.default_rng(3)
    hand = {
        "betas": rng.normal(size=(2, 10)),
        "hand_pose": rng.normal(size=(2, 45)) * 0.3,
        "global_orient": rng.normal(size=(2, 3)),
        "transl": rng.normal(size=(2, 3)),
    }
    shape, orient = rng.normal(size=(2, 5)), rng.normal(size=(2, 3))
    model = FARMLimb.from_dict(data, mano, side=side)
    out = model(**hand, arm_shape=shape, arm_orient=orient, fingertips=True)
    ref = MANO.from_dict(mano, side=side)(**hand, fingertips=True)
    V, J = ref.vertices.shape[1], ref.joints.shape[1]
    np.testing.assert_allclose(out.vertices[:, :V], ref.vertices, atol=1e-12)
    np.testing.assert_allclose(out.joints[:, :J], ref.joints, atol=1e-12)
    np.testing.assert_allclose(out.full_pose, ref.full_pose)
    assert len(model.output_joint_names(fingertips=True)) == out.joints.shape[1] == J + 3
    assert model.num_vertices == out.vertices.shape[1]
    np.testing.assert_array_equal(out.faces[: len(ref.faces)], ref.faces)

    # As the official LimbModel: the wrist of the forearm at that of the hand, moved
    # towards the elbow by a part of its length.
    arm = FARMArm.from_dict(data)(arm_shape=shape, global_orient=orient)
    at = ref.joints[:, 0] + WRIST_GAP * (arm.joints[:, 0] - arm.joints[:, 2])
    np.testing.assert_allclose(out.vertices[:, V:], arm.vertices + at[:, None], atol=1e-12)
    np.testing.assert_allclose(out.joints[:, J:], arm.joints + at[:, None], atol=1e-12)


@pytest.mark.parametrize("side", ["right", "left"])
def test_forearm_follows_the_hand(data, mano, side):
    model = FARMLimb.from_dict(data, mano, side=side)

    def axis(**params):
        elbow, _, wrist = model(**params).joints[0, -3:]
        return (elbow - wrist) / np.linalg.norm(elbow - wrist)

    away = np.array([1.0 if side == "right" else -1.0, 0.0, 0.0])
    np.testing.assert_allclose(axis(), away, atol=1e-12)
    rng = np.random.default_rng(4)
    orient, wrist = rng.normal(size=3), rng.normal(size=3)
    rot = axis_angle_to_matrix(np.stack([orient, wrist]))
    bent = axis(global_orient=orient, wrist_pose=wrist)
    np.testing.assert_allclose(bent, rot[0] @ rot[1] @ away, atol=1e-12)
    # Rotations in the other formats, and a batch given by the forearm only.
    out = model(global_orient=rot[0], wrist_pose=rot[1], pose_format="matrix")
    ref = model(global_orient=orient, wrist_pose=wrist, hand_pose=-model.hands_mean)
    np.testing.assert_allclose(out.vertices, ref.vertices, atol=1e-9)
    assert model(arm_shape=np.zeros((3, 5))).vertices.shape[0] == 3
    with pytest.raises(ValueError, match="either"):
        model(wrist_pose=wrist, arm_orient=orient)


def test_loads_the_official_file(tmp_path, data, mano):
    write_dummy_farm(tmp_path / "EgoForce" / "models" / "arm_model_param_data.npy", data)
    arm = load_model("farm", model_dir=tmp_path)
    assert isinstance(arm, FARMArm)
    np.testing.assert_array_equal(arm().vertices, FARMArm.from_dict(data)().vertices)
    with pytest.raises(ModelNotFoundError, match="MANO"):
        load_model("farm", part="limb", model_dir=tmp_path)
    (tmp_path / "mano").mkdir()
    with open(tmp_path / "mano" / "MANO_LEFT.pkl", "wb") as f:
        pickle.dump(mano, f, protocol=2)
    limb = load_model("farm", part="limb", side="left", model_dir=tmp_path)
    assert isinstance(limb, FARMLimb) and limb.side == "left"
    with pytest.raises(ValueError, match="part"):
        load_model("farm", part="leg")
    with pytest.raises(ModelNotFoundError, match="FARM"):
        load_model("farm", model_dir=tmp_path / "mano")


def test_npy_reader_refuses_other_objects(tmp_path):
    path = tmp_path / "x.npy"
    np.save(path, {"a": Counter()}, allow_pickle=True)
    with pytest.raises(pickle.UnpicklingError, match="Refusing"):
        load_legacy_npy(path)
    np.save(path, np.zeros(3))
    with pytest.raises(ValueError, match="single Python object"):
        load_legacy_npy(path)


def test_real_model():
    root = real_model_dir_or_skip("farm/arm_model_param_data.npy")
    out = FARM(model_dir=root)()
    assert out.vertices.shape == (1, 502, 3) and out.joints.shape == (1, 3, 3)
    assert 0.2 < out.joints[0, 0, 2] < 0.35  # a forearm in metres
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    for side in ("right", "left"):
        limb = FARM(part="limb", side=side, model_dir=root)
        out = limb(hand_pose=-limb.hands_mean)  # a flat hand
        assert out.vertices.shape == (1, 1280, 3) and out.joints.shape == (1, 19, 3)
        hand, elbow = out.joints[0, 4] - out.joints[0, 0], out.joints[0, 16] - out.joints[0, 0]
        cos = hand @ elbow / np.linalg.norm(hand) / np.linalg.norm(elbow)
        assert cos < -0.99  # the forearm continues the hand
