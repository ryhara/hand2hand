from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hand2hand.models.gnm import GNM, GNMBody, GNMHand, _twist_angle
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
RIG = "deformation_rig/"


def _skeleton() -> tuple[list[str], list[int], np.ndarray]:
    """Names, parents and rest positions of a stick figure with the joints of GNM."""
    names, parents, places = [], [], []

    def add(name, parent, place):
        names.append(name)
        parents.append(-1 if parent is None else names.index(parent))
        places.append(place)

    add("hips", None, (0, 0.9, 0))
    for name, parent, y in (
        ("spine_1", "hips", 1.0), ("spine_2", "spine_1", 1.1), ("spine_3", "spine_2", 1.2),
        ("neck", "spine_3", 1.4), ("head", "neck", 1.5),
    ):  # fmt: skip
        add(name, parent, (0, y, 0))
    for side, s in (("left", 1), ("right", -1)):
        add(f"{side}_eye", "head", (0.03 * s, 1.6, 0.1))
    for side, s in (("right", -1), ("left", 1)):
        add(f"{side}_shoulder", "spine_3", (0.02 * s, 1.35, 0))
        add(f"{side}_arm", f"{side}_shoulder", (0.18 * s, 1.35, 0))
        add(f"{side}_elbow", f"{side}_arm", (0.45 * s, 1.35, 0))
        add(f"{side}_hand", f"{side}_elbow", (0.7 * s, 1.35, 0))
        for f, finger in enumerate(FINGERS):
            for k in (1, 2, 3, 4):
                parent = f"{side}_hand" if k == 1 else f"{side}_hand_{finger}_{k - 1}"
                place = ((0.74 + 0.03 * k) * s, 1.35, 0.04 - 0.02 * f)
                add(f"{side}_hand_{finger}_{k}", parent, place)
    for side, s in (("right", -1), ("left", 1)):
        add(f"{side}_leg", "hips", (0.1 * s, 0.85, 0))
        add(f"{side}_knee", f"{side}_leg", (0.1 * s, 0.45, 0))
        add(f"{side}_foot", f"{side}_knee", (0.1 * s, 0.08, 0))
        add(f"{side}_toe_base", f"{side}_foot", (0.1 * s, 0.02, 0.12))
    return names, parents, np.array(places, dtype=np.float64)


def make_dummy_gnm(seed: int = 0, per_joint: int = 6) -> dict:
    """Random arrays in the layout of ``gnm_body.npz`` on a stick figure (no real data)."""
    rng = np.random.default_rng(seed)
    names, parents, joints = _skeleton()
    count = len(names)
    # Joints of the skinning: those of the skeleton and helpers on the limbs.
    followed, drivers, fractions = list(range(count)), [-1] * count, [0.0] * count
    for side in ("right", "left"):
        for joint, driver in (("arm", "arm"), ("elbow", "hand"), ("leg", "leg"), ("knee", "foot")):
            j, d = names.index(f"{side}_{joint}"), names.index(f"{side}_{driver}")
            if joint == driver:
                drivers[j] = j
            for k in (1, 2, 3):
                followed.append(j)
                drivers.append(d)
                fractions.append(k / 4)
    owner = np.repeat(np.arange(len(followed)), per_joint)
    v = len(owner)
    vertices = joints[np.array(followed)[owner]] + rng.normal(size=(v, 3)) * 0.02
    weights = np.zeros((len(followed), v))
    weights[owner, np.arange(v)] = 0.8
    weights[rng.integers(0, len(followed), size=v), np.arange(v)] += 0.2

    bones = [i for i, n in enumerate(names) if n != "hips" and not n.endswith("_eye")]
    identity = [f"skel_{names[j]}" for j in bones]
    identity += [f"{word}_{k:03d}" for word, n in
                 (("body", 12), ("face", 8), ("teeth", 2), ("hand", 8), ("eyes", 2))
                 for k in range(n)]  # fmt: skip
    expression = [f"{word}_{k:03d}" for word, n in
                  (("left_eye_region", 12), ("right_eye_region", 12), ("lower_face_region", 24),
                   ("tongue", 2), ("pupils", 1))
                  for k in range(n)]  # fmt: skip
    vertex_basis = rng.normal(size=(len(identity), v, 3)) * 2e-3
    head = np.isin(np.array(followed)[owner], [names.index("head"), names.index("neck")])
    for i, name in enumerate(identity):
        if name.startswith(("face_", "teeth_", "eyes_")):
            vertex_basis[i, ~head] = 0.0
    expression_basis = rng.normal(size=(len(expression), v, 3)) * 2e-3
    expression_basis[:, ~head] = 0.0
    joint_basis = np.zeros((len(identity), count, 3))
    joint_basis[: len(bones)] = rng.normal(size=(len(bones), count, 3)) * 0.02
    groups = np.stack((np.ones(v), head.astype(float)))
    as_f4 = lambda a: np.asarray(a, dtype=np.float32)  # noqa: E731
    return {
        "version": np.array("4.0"),
        "variant": np.array("body"),
        "rotation_frame": np.array("bone_aligned"),
        "template_vertex_positions": as_f4(vertices),
        "template_joint_positions": as_f4(joints),
        "vertex_identity_basis": as_f4(vertex_basis),
        "joint_identity_basis": as_f4(joint_basis),
        "expression_basis": as_f4(expression_basis),
        "identity_names": np.array(identity),
        "joint_names": np.array(names),
        "expression_names": np.array(expression),
        "joint_parent_indices": np.array(parents, dtype=np.int32),
        "triangles": rng.integers(0, v, size=(2 * v, 3)).astype(np.int32),
        "bone_aligned_template_joint_orientations": as_f4(
            Rotation.random(count, random_state=seed).as_matrix()
        ),
        "vertex_groups": as_f4(groups),
        "vertex_group_names": np.array(["skin_exterior", "head"]),
        "skeletal_pca_mapping": as_f4(rng.normal(size=(len(bones), len(bones))) * 0.01),
        f"{RIG}skinning_weights": as_f4(weights),
        f"{RIG}control_joint_indices": np.array(followed, dtype=np.int32),
        f"{RIG}twist_driver_indices": np.array(drivers, dtype=np.int32),
        f"{RIG}twist_fractions": as_f4(fractions),
    }


def random_gnm_params(model: GNM, rng, batch: int = 2, scale: float = 0.3) -> dict:
    params = {
        "identity": rng.normal(size=(batch, len(model.identity_names))) * scale,
        model.pose_name: rng.normal(size=(batch, model.pose_size)) * scale,
        "global_orient": rng.normal(size=(batch, 3)) * scale,
        "transl": rng.normal(size=(batch, 3)) * scale,
    }
    if model.expression_names:
        params["expression"] = rng.normal(size=(batch, len(model.expression_names))) * scale
    return params


@pytest.fixture(scope="module")
def data() -> dict:
    return make_dummy_gnm()


@pytest.fixture(scope="module")
def body(data) -> GNM:
    return GNM.from_arrays(data, part="body")


def test_zero_parameters_give_the_template(data, body):
    assert isinstance(body, GNMBody)
    out = body()
    np.testing.assert_allclose(out.vertices[0], data["template_vertex_positions"], atol=1e-6)
    np.testing.assert_allclose(out.joints[0], data["template_joint_positions"], atol=1e-6)


def test_blend_shapes_are_linear_at_rest(data, body):
    rng = np.random.default_rng(1)
    identity = rng.normal(size=len(body.identity_names))
    expression = rng.normal(size=len(body.expression_names))
    out = body(identity=identity, expression=expression)
    expected = (
        data["template_vertex_positions"]
        + np.einsum("k,kvc->vc", identity, data["vertex_identity_basis"])
        + np.einsum("k,kvc->vc", expression, data["expression_basis"])
    )
    np.testing.assert_allclose(out.vertices[0], expected, atol=1e-6)


def test_some_vertices_are_the_same_as_in_the_whole_mesh(body):
    params = random_gnm_params(body, np.random.default_rng(2))
    whole = body(**params).vertices
    index = np.array([5, 0, 40, 41, body.num_vertices - 1])
    pose = params.pop("body_pose")
    _, some = body.evaluate(**params, pose=pose, index=index)
    np.testing.assert_allclose(some, whole[:, index], atol=1e-12)


@pytest.mark.parametrize("side", ["right", "left"])
def test_hand_is_the_hand_of_the_body(data, body, side):
    hand = GNM.from_arrays(data, side=side)
    assert isinstance(hand, GNMHand) and hand.side == side
    assert len(hand.joint_names) == 21 and hand.joint_names[0] == f"{side}_hand"
    np.testing.assert_array_equal(hand().joints[0, 0], np.zeros(3))
    rng = np.random.default_rng(3)
    params = random_gnm_params(hand, rng, batch=1)
    params["global_orient"][:] = params["transl"][:] = 0.0
    wrist = body.joint_names.index(f"{side}_hand")
    identity = np.zeros((1, len(body.identity_names)))
    identity[:, hand.body_identity_index] = params["identity"]
    pose = np.zeros((1, body.pose_size))
    pose[:, 3 * wrist : 3 * wrist + hand.pose_size] = params["hand_pose"]
    whole, part = body(identity=identity, body_pose=pose), hand(**params)
    root = whole.joints[0, wrist]
    np.testing.assert_allclose(
        part.joints[0], whole.joints[0, wrist : wrist + 21] - root, atol=1e-12
    )
    distance = np.linalg.norm(part.vertices[0][:, None] - (whole.vertices[0] - root), axis=-1)
    # Vertices with a part of their skinning elsewhere on the body at rest move alike.
    assert distance.min(axis=1).max() < 1e-6


def test_root_rotation_and_translation_are_rigid(body):
    rng = np.random.default_rng(4)
    params = random_gnm_params(body, rng, batch=1)
    rest = body(**{**params, "global_orient": np.zeros(3), "transl": np.zeros(3)})
    out = body(**params)
    turn = Rotation.from_rotvec(params["global_orient"][0]).as_matrix()
    root = rest.joints[0, 0]
    expected = (rest.vertices[0] - root) @ turn.T + root + params["transl"][0]
    np.testing.assert_allclose(out.vertices[0], expected, atol=1e-12)


def test_split_rotations(body):
    rotations = np.random.default_rng(5).normal(size=(2, len(body.joint_names), 3)) * 0.3
    split = body.split_rotations(rotations)
    np.testing.assert_allclose(
        split["global_orient"],
        np.einsum("mn,bn->bm", body.bone_axes[0], rotations[:, 0]),
        atol=1e-12,
    )
    np.testing.assert_array_equal(split["body_pose"], rotations[:, 1:].reshape(2, -1))


def test_twist_angle():
    rng = np.random.default_rng(6)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    # About the axis itself: the angle as it is, beyond half a turn too.
    for angle in (0.0, 1e-8, 0.7, -2.0, 4.0, -5.0):
        np.testing.assert_allclose(_twist_angle(axis * angle, axis), angle, atol=1e-12)
    # With a swing: what is left without the twist turns about an axis orthogonal to it.
    rotation = rng.normal(size=3)
    twist = Rotation.from_rotvec(axis * _twist_angle(rotation, axis))
    swing = (Rotation.from_rotvec(rotation) * twist.inv()).as_rotvec()
    assert abs(swing @ axis) < 1e-12


def test_helper_joints_take_a_part_of_the_twist(data, body):
    """Turning the hand about the bone of the forearm turns the helpers by 1/4, 2/4, 3/4."""
    wrist, elbow = (body.joint_names.index(n) for n in ("right_hand", "right_elbow"))
    axis = body.bone_axes[elbow, :, 2]
    pose = np.zeros((body.pose_size // 3, 3))
    pose[wrist - 1] = body.bone_axes[wrist].T @ axis  # one radian about that bone
    drivers = data[f"{RIG}twist_driver_indices"]
    helpers = [d for d in np.nonzero(drivers == wrist)[0]]
    assert len(helpers) == 3
    rotations = np.concatenate(
        (np.zeros((1, 3)), np.einsum("jmn,jn->jm", body.bone_axes[1:], pose))
    )
    rest = body.joint_template[None]
    still = np.tile(np.eye(4), (1, len(body.joint_names), 1, 1))
    skin = body._skinning_transforms(still, rotations[None], rest)[0]
    for helper, part in zip(helpers, (0.25, 0.5, 0.75)):
        expected = Rotation.from_rotvec(axis * part).as_matrix()
        np.testing.assert_allclose(skin[helper, :3, :3], expected, atol=1e-6)
        centre = rest[0, elbow]  # the helper turns about the elbow
        np.testing.assert_allclose(skin[helper, :3, :3] @ centre + skin[helper, :3, 3], centre)


def test_load_from_files(tmp_path, data, body):
    folder = tmp_path / "gnm" / "v4_0"
    folder.mkdir(parents=True)
    np.savez_compressed(folder / "gnm_body.npz", **data)
    params = random_gnm_params(body, np.random.default_rng(7))
    loaded = GNM(part="body", model_dir=tmp_path)
    np.testing.assert_array_equal(loaded(**params).vertices, body(**params).vertices)
    assert GNM(side="left", model_dir=folder).side == "left"
    np.savez(tmp_path / "gnm_body.npz", **{**data, "variant": np.array("head")})
    with pytest.raises(ValueError, match="GNM Body"):
        GNM(part="body", model_dir=tmp_path / "gnm_body.npz")


def test_errors(tmp_path, data, body):
    with pytest.raises(ModelNotFoundError, match="google/gnm-v4"):
        GNM(model_dir=tmp_path)
    with pytest.raises(ValueError, match="part"):
        GNM(part="head")
    with pytest.raises(ValueError, match="side"):
        GNM.from_arrays(data, side="up")
    with pytest.raises(TypeError, match="hand_pose"):
        body(hand_pose=np.zeros(60))
    with pytest.raises(ValueError, match="Expected"):
        body(identity=np.zeros(5))


def test_real_model_loads():
    root = real_model_dir_or_skip("gnm/v4_0/gnm_body.npz")
    body = GNM(part="body", model_dir=root)
    assert (body.num_vertices, len(body.joint_names)) == (37105, 64)
    assert (len(body.identity_names), len(body.expression_names)) == (352, 383)
    height = np.ptp(body().vertices[0, :, 1])
    assert abs(height - 1.708) < 1e-3
    hand = GNM(side="right", model_dir=root)
    assert (hand.num_vertices, len(hand.joint_names)) == (2641, 21)
    # The last joint of each finger is at the fingertip.
    out = hand()
    tips = [j for j, n in enumerate(hand.joint_names) if n.endswith("_4")]
    distance = np.linalg.norm(out.vertices[0][:, None] - out.joints[0, tips], axis=-1)
    assert distance.min(axis=0).max() < 5e-3
