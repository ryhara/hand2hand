from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.sparse
from scipy.spatial.transform import Rotation

from hand2hand.conversion import BODY_KEYPOINTS, convert, evaluate, get_adapter
from hand2hand.conversion.base import (
    BODY_EXTREMITIES,
    BODY_FINGER_JOINTS,
    BODY_JOINTS,
    extremity_vertices,
)
from hand2hand.models.gnm import GNM
from hand2hand.models.smpl import JOINT_NAMES as SMPL_JOINTS
from hand2hand.models.smpl import SMPL
from hand2hand.models.smplx import JOINT_NAMES as SMPLX_JOINTS
from hand2hand.models.smplx import SMPLX
from tests.conftest import real_model_dir_or_skip
from tests.models.test_gnm import make_dummy_gnm, random_gnm_params

# A stick figure facing +z, y up (metres): rest positions of the joints of SMPL.
_REST = {
    "pelvis": (0, 0, 0), "spine1": (0, 0.1, 0), "spine2": (0, 0.25, 0), "spine3": (0, 0.3, 0),
    "neck": (0, 0.5, 0), "head": (0, 0.6, 0),
    "left_hip": (0.08, -0.08, 0), "left_knee": (0.1, -0.5, 0), "left_ankle": (0.1, -0.9, -0.03),
    "left_foot": (0.1, -0.95, 0.1), "left_collar": (0.08, 0.45, 0),
    "left_shoulder": (0.18, 0.45, 0), "left_elbow": (0.45, 0.45, 0),
    "left_wrist": (0.7, 0.45, 0), "left_hand": (0.78, 0.45, 0),
}  # fmt: skip
_PARENT = {
    "spine1": "pelvis", "spine2": "spine1", "spine3": "spine2", "neck": "spine3", "head": "neck",
    "hip": "pelvis", "knee": "hip", "ankle": "knee", "foot": "ankle", "collar": "spine3",
    "shoulder": "collar", "elbow": "shoulder", "wrist": "elbow", "hand": "wrist",
}  # fmt: skip


def _rest_position(name: str) -> np.ndarray:
    if name.startswith("right_"):
        return _rest_position("left_" + name[6:]) * (-1, 1, 1)
    if name in _REST:
        return np.array(_REST[name], dtype=np.float64)
    # Joints that SMPL does not have (fingers, jaw, eyes): near their parent.
    side = name.split("_")[0]
    base = _rest_position(f"{side}_wrist" if side in ("left", "right") else "head")
    return base + np.array([0.05 if side == "left" else -0.05, 0.0, 0.02])


def _parent(name: str, names: tuple[str, ...]) -> int:
    side, _, rest = name.partition("_")
    if name == "pelvis":
        return -1
    if name in _PARENT:
        return names.index(_PARENT[name])
    if side in ("left", "right") and rest in _PARENT:
        parent = _PARENT[rest]
        return names.index(parent if parent in names else f"{side}_{parent}")
    if side in ("left", "right") and rest[:-1] in ("index", "middle", "pinky", "ring", "thumb"):
        return names.index(
            f"{side}_wrist" if rest.endswith("1") else name[:-1] + str(int(rest[-1]) - 1)
        )
    return names.index("head")  # jaw, eyes


def make_dummy_body_dict(names: tuple[str, ...], seed: int = 0, per_joint: int = 12) -> dict:
    """Random SMPL-shaped data on a stick figure (no real model data)."""
    rng = np.random.default_rng(seed)
    n = len(names)
    parents = [_parent(name, names) for name in names]
    assert all(p < j for j, p in enumerate(parents))
    rest = np.stack([_rest_position(name) for name in names])
    owner = np.repeat(np.arange(n), per_joint)
    vertices = rest[owner] + rng.normal(size=(n * per_joint, 3)) * 0.03
    weights = np.full((len(owner), n), 0.2 / (n - 1))
    weights[np.arange(len(owner)), owner] = 0.8
    j_reg = np.zeros((n, len(owner)))
    j_reg[owner, np.arange(len(owner))] = 1.0 / per_joint
    # Shape components that scale the figure along each axis, then noise.
    shapedirs = rng.normal(size=(len(owner), 3, 400 if n > 24 else 10)) * 2e-3
    for axis in range(3):
        shapedirs[:, axis, axis] += vertices[:, axis] * 0.05
    data = {
        "v_template": vertices,
        "shapedirs": shapedirs,
        "posedirs": rng.normal(size=(len(owner), 3, 9 * (n - 1))) * 1e-4,
        "J_regressor": j_reg,
        "weights": weights,
        "f": rng.integers(0, len(owner), size=(2 * len(owner), 3)).astype(np.uint32),
        "kintree_table": np.array([[2**32 - 1] + parents[1:], list(range(n))], dtype=np.int64),
    }
    if n > 24:
        for side in "lr":
            data[f"hands_components{side}"] = np.eye(45)
            data[f"hands_mean{side}"] = rng.normal(size=45) * 0.1
    return data


@pytest.fixture(scope="module")
def smpl() -> SMPL:
    return SMPL.from_dict(make_dummy_body_dict(SMPL_JOINTS, seed=1))


@pytest.fixture(scope="module")
def smplx() -> SMPLX:
    return SMPLX.from_dict(make_dummy_body_dict(SMPLX_JOINTS, seed=2))


def _random(adapter, rng, batch=2, scale=0.2):
    x = adapter.default_params(batch)
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(batch, g.size)) * scale
    return x


def test_extremities_are_found_from_the_rest_pose():
    vertices = np.array(
        [[0, 1.0, 0], [0, 0.9, 0.2], [0, 0.8, 0], [0.1, -1, 0.3], [0.1, -1, 0.1], [0.1, -1, -0.2],
         [0.1, -0.8, 0], [-0.1, -1, 0.3], [-0.1, -1, 0.1], [-0.1, -1, -0.2], [-0.1, -0.8, 0]],
        dtype=np.float64,
    )  # fmt: skip
    dominant = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
    joints = {
        "pelvis": (9, np.zeros(3)), "neck": (9, np.array([0, 0.7, 0])),
        "left_shoulder": (9, np.array([0.2, 0.6, 0])),
        "right_shoulder": (9, np.array([-0.2, 0.6, 0])),
        "head": (0, np.array([0, 0.9, 0])),
        "left_foot": (1, np.zeros(3)), "left_ankle": (2, np.zeros(3)),
        "right_foot": (3, np.zeros(3)), "right_ankle": (4, np.zeros(3)),
    }  # fmt: skip
    assert extremity_vertices(vertices, dominant, joints) == {
        "head_top": 0, "nose": 1, "left_toe": 3, "left_heel": 5, "right_toe": 7, "right_heel": 9,
    }  # fmt: skip


@pytest.mark.parametrize("name", ["smpl", "smplx"])
def test_body_adapter_matches_the_model(name, request):
    model = request.getfixturevalue(name)
    adapter = get_adapter(model, part="body")
    fingers = BODY_FINGER_JOINTS if name == "smplx" else ()
    assert adapter.part == "body"
    assert adapter.keypoint_names == BODY_JOINTS + fingers + BODY_EXTREMITIES
    rng = np.random.default_rng(0)
    x = _random(adapter, rng)
    if name == "smplx":
        x["expression_rest"] = rng.normal(size=(2, 90))
    params = adapter.to_model_params(x)
    out = model(**params)
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-10)
    joints = adapter.keypoints(x)
    np.testing.assert_allclose(joints[:, :22], out.joints[:, :22], atol=1e-10)
    np.testing.assert_allclose(
        joints[:, -len(BODY_EXTREMITIES) :],
        out.vertices[:, adapter._extremities],
        atol=1e-10,
    )
    # The parameters survive a round trip through the model's arguments.
    again = adapter.from_model_params(**params)
    for key, value in x.items():
        np.testing.assert_allclose(again[key], value, atol=1e-12)

    rotation = Rotation.random(2, random_state=1).as_matrix()
    translation = rng.normal(size=(2, 3))
    moved = adapter.keypoints(adapter.apply_rigid(x, rotation, translation))
    expected = np.einsum("bij,bkj->bki", rotation, joints) + translation[:, None]
    np.testing.assert_allclose(moved, expected, atol=1e-9)


def test_gnm_body_adapter_matches_the_model():
    model = GNM.from_arrays(make_dummy_gnm(), part="body")
    adapter = get_adapter(model, part="body")
    rng = np.random.default_rng(0)
    # What is not fitted (eyes, fingertips, further components) is kept as given.
    params = random_gnm_params(model, rng)
    x = adapter.from_model_params(**params)
    out = model(**params)
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-12)
    for name, value in adapter.to_model_params(x).items():
        np.testing.assert_allclose(value, params[name], atol=1e-12)
    joints = adapter.keypoints(x)
    knee = model.joint_names.index("left_knee")
    np.testing.assert_allclose(
        joints[:, adapter.keypoint_names.index("left_knee")], out.joints[:, knee], atol=1e-12
    )
    # The base of a thumb is matched along its first bone (as for the hand).
    first, following = (model.joint_names.index(f"left_hand_thumb_{k}") for k in (1, 2))
    np.testing.assert_allclose(
        joints[:, adapter.keypoint_names.index("left_thumb1")],
        0.6 * out.joints[:, first] + 0.4 * out.joints[:, following],
        atol=1e-12,
    )
    rotation = Rotation.random(2, random_state=1).as_matrix()
    translation = rng.normal(size=(2, 3))
    moved = adapter.keypoints(adapter.apply_rigid(x, rotation, translation))
    expected = np.einsum("bij,bkj->bki", rotation, joints) + translation[:, None]
    np.testing.assert_allclose(moved, expected, atol=1e-9)


def test_real_gnm_conversions():
    root = real_model_dir_or_skip("gnm/v4_0/gnm_body.npz")
    real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    pose = np.zeros(63)
    pose[[0, 3 * 17 + 1]] = -0.4, -0.8  # a hip and an elbow
    params = {"betas": [1.0, -0.5], "body_pose": pose}
    result = convert(params, src="smplx", dst="gnm", model_dir=root)
    metrics = result.evaluate()
    assert result.part == "body"
    assert metrics.mpjpe[0] < 8e-3 and metrics.volume_iou[0] > 0.85


def test_body_part_is_chosen_from_the_models(smpl, smplx):
    params = {"body_pose": np.random.default_rng(3).normal(size=69) * 0.2, "transl": [0.1, 0, 0]}
    result = convert(params, src=smpl, dst=smplx, fit_surface=False)
    assert result.part == "body" and result.keypoint_names == BODY_JOINTS + BODY_EXTREMITIES
    assert result.params["body_pose"].shape == (1, 63)
    # Without fitting anything, the target starts from the source pose (same skeleton).
    np.testing.assert_allclose(
        get_adapter(smplx, part="body").init_from(
            get_adapter(smplx, part="body").default_params(),
            get_adapter(smpl, part="body"),
            get_adapter(smpl, part="body").from_model_params(**params),
        )["body_pose"][0],
        params["body_pose"][:63],
    )
    metrics = evaluate(params, result.params, src=smpl, dst=smplx)
    assert metrics.keypoint_names == result.keypoint_names
    np.testing.assert_allclose(metrics.mpjpe, result.errors.mean(axis=1), atol=1e-12)


def test_same_model_round_trip_recovers_the_keypoints(smpl):
    adapter = get_adapter(smpl, part="body")
    params = adapter.to_model_params(_random(adapter, np.random.default_rng(4), batch=1))
    result = convert(params, src=smpl, dst=smpl, fit_surface=False)
    # Not exact: the priors pull a random pose (its twists about the bones) towards rest.
    assert result.errors.max() < 4e-3


def test_twist_about_the_bones_is_penalised(smpl):
    """Keypoints leave the twist of the neck, the trunk and the limbs open: without the
    prior a fit turns one joint and the next one back."""
    adapter = get_adapter(smpl, part="body")
    penalty = next(g.penalty for g in adapter.groups if g.name == "body_pose")
    assert penalty.shape == (35, 69)
    names = smpl.joint_names
    joints = smpl.J_regressor @ smpl.v_template
    for joint, towards in (("neck", "head"), ("spine3", "neck"), ("left_elbow", "left_wrist")):
        j, bone = names.index(joint), joints[names.index(towards)] - joints[names.index(joint)]
        row = penalty[j - 1].reshape(-1, 3)
        np.testing.assert_allclose(row[j - 1], 0.02 * bone / np.linalg.norm(bone))
        assert np.count_nonzero(row.any(axis=1)) == 1
    # Where the chain ends, the bone points away from the parent.
    j = names.index("head")
    bone = joints[j] - joints[names.index("neck")]
    np.testing.assert_allclose(
        penalty[j - 1, 3 * (j - 1) : 3 * j], 0.02 * bone / np.linalg.norm(bone)
    )


def test_the_spine_is_kept_from_bending_back_and_forth(smpl):
    """A source without keypoints on the trunk leaves the joints of the spine and the
    collars open: the prior is on the difference between successive joints of the spine
    (an even bend is free) and on the collars."""
    adapter = get_adapter(smpl, part="body")
    penalty = next(g.penalty for g in adapter.groups if g.name == "body_pose")[23:]
    names = smpl.joint_names
    pose = np.zeros((len(names) - 1, 3))
    for joint in ("spine1", "spine2", "spine3"):
        pose[names.index(joint) - 1] = [0.3, -0.1, 0.2]
    np.testing.assert_allclose(penalty @ pose.ravel(), 0.0, atol=1e-12)
    pose[names.index("spine2") - 1] += [0.5, 0.0, 0.0]
    np.testing.assert_allclose(np.abs(penalty @ pose.ravel()).sum(), 2 * 0.02 * 0.5)
    pose[:] = 0.0
    pose[names.index("left_collar") - 1] = [0.0, 0.0, 1.0]
    np.testing.assert_allclose(np.abs(penalty @ pose.ravel()).sum(), 0.01)


def test_the_weights_of_the_priors_can_be_changed(smpl):
    from hand2hand import conversion_priors

    defaults = conversion_priors(smpl, part="body")
    assert defaults == {
        "body_pose": 1e-3, "betas": 1e-3, "twist": 0.02, "spine": 0.02, "collar": 0.01
    }  # fmt: skip

    # A pose that only twists the head about its bone: the twist prior alone holds it back.
    names = smpl.joint_names
    joints = smpl.J_regressor @ smpl.v_template
    bone = joints[names.index("head")] - joints[names.index("neck")]
    pose = np.zeros((1, 69))
    j = names.index("head")
    pose[0, 3 * (j - 1) : 3 * j] = 0.6 * bone / np.linalg.norm(bone)
    twist = {}
    for weight in (0.0, 0.02, 1.0):
        result = convert(
            {"body_pose": pose}, src=smpl, dst=smpl, fit_surface=False, priors={"twist": weight}
        )
        twist[weight] = np.linalg.norm(result.params["body_pose"][0, 3 * (j - 1) : 3 * j])
    assert twist[0.0] > twist[0.02] > twist[1.0]
    assert twist[1.0] < 0.1
    np.testing.assert_allclose(
        convert({"body_pose": pose}, src=smpl, dst=smpl, fit_surface=False).params["body_pose"],
        convert({"body_pose": pose}, src=smpl, dst=smpl, fit_surface=False, priors=defaults).params[
            "body_pose"
        ],
    )

    with pytest.raises(ValueError, match="No prior named"):
        convert({}, src=smpl, dst=smpl, priors={"twists": 0.1})
    with pytest.raises(ValueError, match="not negative"):
        convert({}, src=smpl, dst=smpl, priors={"twist": -1.0})


def test_an_expression_is_fitted_only_when_the_source_has_one(smpl, smplx):
    """Otherwise the expression and the jaw take up how differently two models shape a
    face."""
    rng = np.random.default_rng(7)
    pose = {"body_pose": rng.normal(size=(1, 69)) * 0.1}
    result = convert(pose, src=smpl, dst=smplx, fit_surface=False)
    assert not np.any(result.params["expression"])
    assert not np.any(result.params["jaw_pose"])

    adapter = get_adapter(smplx, part="body")
    assert not adapter.has_expression(adapter.from_model_params())
    assert adapter.has_expression(adapter.from_model_params(jaw_pose=[[0.2, 0.0, 0.0]]))
    expression = np.zeros((1, 100))
    expression[0, 40] = 1.0  # beyond the fitted components
    assert adapter.has_expression(adapter.from_model_params(expression=expression))
    opened = convert({"jaw_pose": [[0.3, 0.0, 0.0]]}, src=smplx, dst=smplx, fit_surface=False)
    assert np.any(opened.params["jaw_pose"])  # fitted (keypoints alone do not find it)


def test_fingers_are_fitted_only_when_the_source_can_pose_them(smpl, smplx):
    """Otherwise nothing says where the fingers are: they stay as they were given."""
    rng = np.random.default_rng(3)
    pose = {"body_pose": rng.normal(size=(1, 69)) * 0.1}
    given = {"left_hand_pose": rng.normal(size=(1, 45)) * 0.1, "flat_hand_mean": True}
    result = convert(pose, src=smpl, dst=smplx, fit_surface=False, init=given)
    np.testing.assert_allclose(result.params["left_hand_pose"], given["left_hand_pose"])
    assert not np.any(result.params["right_hand_pose"])
    assert np.any(result.params["body_pose"])

    # Between two models with fingers they are fitted, with the prior on their twist.
    adapter = get_adapter(smplx, part="body")
    hands = [g for g in adapter.groups if g.fingers]
    assert [g.name for g in hands] == ["left_hand_pose", "right_hand_pose"]
    names = smplx.joint_names
    joints = smplx.J_regressor @ smplx.v_template
    penalty = hands[0].penalty
    assert penalty.shape == (15, 45)
    first = names.index("left_index1")
    bone = joints[names.index("left_index2")] - joints[first]
    k = first - (1 + 21 + 3)  # after the pelvis, the body, the jaw and the eyes
    np.testing.assert_allclose(penalty[k, 3 * k : 3 * k + 3], 0.02 * bone / np.linalg.norm(bone))
    closed = {"left_hand_pose": np.tile([0.0, 0.0, 0.4], (1, 15)), "flat_hand_mean": True}
    result = convert(closed, src=smplx, dst=smplx, fit_surface=False)
    assert np.any(result.params["left_hand_pose"])


def test_vertex_correspondence_is_read_from_the_model_dir(tmp_path, smpl):
    # A second model with the same vertices in another order, and the matrix between them.
    data = make_dummy_body_dict(SMPL_JOINTS, seed=1)
    order = np.random.default_rng(5).permutation(len(data["v_template"]))
    for key in ("v_template", "shapedirs", "posedirs", "weights"):
        data[key] = data[key][order]
    data["J_regressor"] = data["J_regressor"][:, order]
    data["f"] = np.argsort(order)[data["f"]].astype(np.uint32)
    target = get_adapter(SMPL.from_dict(data), part="body")
    target.model_name = "smplh"  # stands for another model of the family
    source = get_adapter(smpl, part="body")
    assert target.vertex_correspondence(source) is None  # no file: closest points are used

    n = len(order)
    matrix = scipy.sparse.coo_matrix((np.ones(n), (np.arange(n), order)), shape=(n, 2 * n))
    (tmp_path / "model_transfer").mkdir()
    with open(tmp_path / "model_transfer" / "smpl2smplh_deftrafo_setup.pkl", "wb") as f:
        pickle.dump({"mtx": matrix}, f, protocol=2)
    target.model_dir = tmp_path
    matrix, index = target.vertex_correspondence(source)
    assert matrix.shape == (n, n)
    assert not target._beyond_wrist[index].any() and len(index) < n
    x = _random(source, np.random.default_rng(6), batch=1)
    np.testing.assert_allclose(
        (matrix @ source.surface_vertices(x)[0])[index],
        target.surface_vertices(x, index)[0],
        atol=1e-10,
    )


def test_real_smpl_to_smplx_follows_the_surface():
    root = real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    real_model_dir_or_skip(
        "SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl"
    )
    rng = np.random.default_rng(0)
    params = {"betas": rng.normal(size=10), "body_pose": rng.normal(size=69) * 0.2}
    result = convert(params, src="smpl", dst="smplx", model_dir=root)
    metrics = result.evaluate()
    assert metrics.surface_distance[0] < 6e-3 and metrics.volume_iou[0] > 0.85
    back = convert(result.params, src="smplx", dst="smpl", model_dir=root).evaluate()
    assert back.surface_distance[0] < 6e-3


def test_real_mhr_body_adapter_and_conversion():
    root = real_model_dir_or_skip("mhr/assets/rig.npz")
    real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    adapter = get_adapter("mhr", model_dir=root, part="body")
    assert set(adapter.keypoint_names) < set(BODY_KEYPOINTS)
    rng = np.random.default_rng(0)
    x = _random(adapter, rng, batch=2, scale=0.1)
    # Loaded by name, the model has its pose correctives (stored in single precision),
    # and the adapter applies them as the model does.
    assert adapter.pose_correctives
    params = adapter.to_model_params(x)
    assert params["apply_correctives"] is True
    out = adapter.model(**params)
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-7)
    some = np.arange(0, adapter.model.num_vertices, 37)
    np.testing.assert_allclose(adapter.surface_vertices(x, some), out.vertices[:, some], atol=1e-7)
    plain = get_adapter("mhr", model_dir=root, part="body", pose_correctives=False)
    params = plain.to_model_params(x)
    assert params["apply_correctives"] is False
    np.testing.assert_allclose(
        plain.surface_vertices(x), adapter.model(**params).vertices, atol=1e-9
    )
    joints = adapter.keypoints(x)
    pelvis = adapter.model.joint_index("root")
    np.testing.assert_allclose(joints[:, 0], out.joints[:, pelvis], atol=1e-9)
    rotation = Rotation.random(2, random_state=1).as_matrix()
    translation = rng.normal(size=(2, 3))
    moved = adapter.keypoints(adapter.apply_rigid(x, rotation, translation))
    expected = np.einsum("bij,bkj->bki", rotation, joints) + translation[:, None]
    np.testing.assert_allclose(moved, expected, atol=1e-8)

    params = {"betas": rng.normal(size=10) * 0.5, "body_pose": rng.normal(size=63) * 0.2}
    result = convert(params, src="smplx", dst="mhr", model_dir=root, fit_surface=False)
    assert result.part == "body" and "spine3" not in result.keypoint_names
    assert result.errors.mean() < 0.01


def test_models_with_the_same_mesh_correspond_vertex_to_vertex(smpl):
    source = get_adapter(smpl, part="body")
    target = get_adapter(SMPL.from_dict(make_dummy_body_dict(SMPL_JOINTS, seed=1)), part="body")
    target.model_name = "smplh"  # SMPL+H has the mesh of SMPL
    matrix, index = target.vertex_correspondence(source)
    assert (matrix != scipy.sparse.identity(smpl.num_vertices)).nnz == 0
    assert not target._beyond_wrist[index].any()


def test_real_mhr_uses_the_official_surface_mappings():
    root = real_model_dir_or_skip("mhr/mhr_smpl_conversion/assets/smplx2mhr_mapping.npz")
    real_model_dir_or_skip("mhr/assets/lod1.npz")
    real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    mhr = get_adapter("mhr", model_dir=root, part="body")
    smplx = get_adapter("smplx", model_dir=root, part="body")
    to_mhr, index = mhr.vertex_correspondence(smplx)
    to_smplx, back_index = mhr.correspondence_to(smplx)
    assert to_mhr.shape == (18439, 10475) and to_smplx.shape == (10475, 18439)
    assert len(index) == 18439  # both can pose the fingers: the hands are matched too
    smpl = get_adapter("smpl", model_dir=root, part="body")
    assert len(mhr.vertex_correspondence(smpl)[1]) < 18439  # SMPL cannot: without the hands
    # The two mappings agree: there and back gives the same surface.
    vertices = smplx.surface_vertices(smplx.default_params())[0]
    error = np.linalg.norm(to_smplx @ (to_mhr @ vertices) - vertices, axis=1)[back_index]
    assert error.mean() < 3e-3

    rng = np.random.default_rng(0)
    params = {
        "betas": rng.normal(size=10) * 0.5,
        "body_pose": rng.normal(size=63) * 0.2,
        "right_hand_pose": np.tile([0.0, 0.0, -0.6], 15),  # a closed hand
        "flat_hand_mean": True,
    }
    result = convert(params, src="smplx", dst="mhr", model_dir=root)
    metrics = result.evaluate()
    assert metrics.surface_distance[0] < 8e-3 and metrics.volume_iou[0] > 0.8
    # The fingers follow: the finger joints of the closed hand are matched.
    fingers = [i for i, n in enumerate(result.keypoint_names) if n.startswith("right_index")]
    assert result.errors[0, fingers].mean() < 0.015


def test_real_mhr_angles_come_back_within_half_a_turn():
    """A fit can leave an angle whole turns away, which is the same pose."""
    root = real_model_dir_or_skip("mhr/assets/rig.npz")
    adapter = get_adapter("mhr", model_dir=root, part="body", pose_correctives=False)
    names = adapter.model.parameter_names
    rng = np.random.default_rng(0)
    x = adapter.default_params(2)
    x["fingers"] = rng.normal(size=x["fingers"].shape) * 20
    x["body_pose"] = rng.normal(size=x["body_pose"].shape) * 0.2
    turned = names.index("r_elbow_bend")
    x["body_pose"][:, adapter._index["body_pose"].index(turned)] += 4 * np.pi
    params = adapter.to_model_params(x)
    values = params["model_parameters"]
    assert np.abs(values[:, adapter._index["fingers"]]).max() <= np.pi + 1e-9
    assert np.abs(values[:, turned]).max() < 1.0
    np.testing.assert_allclose(
        adapter.model(**params).vertices, adapter.surface_vertices(x), atol=1e-9
    )


def test_real_mhr_spine_is_kept_from_bending_back_and_forth():
    """As for the SMPL family: the prior is on the difference between the lower and the
    upper spine, so an even bend is free."""
    from hand2hand import conversion_priors

    root = real_model_dir_or_skip("mhr/assets/rig.npz")
    adapter = get_adapter("mhr", model_dir=root, part="body", pose_correctives=False)
    priors = conversion_priors(adapter)
    assert priors["spine"] == 0.02 and priors["flexible"] == 0.02
    group = next(g for g in adapter.groups if g.name == "body_pose")
    spine = group.penalties["spine"]
    names = adapter.model.parameter_names
    at = {names[i]: k for k, i in enumerate(adapter._index["body_pose"])}
    pose = np.zeros(group.size)
    for name, value in (("spine_bend", 0.4), ("spine_lean", -0.2), ("spine_twist", 0.1)):
        pose[[at[f"{name}0"], at[f"{name}1"]]] = value
    np.testing.assert_allclose(spine.rows @ pose, 0.0, atol=1e-12)
    pose[at["spine_bend0"]], pose[at["spine_bend1"]] = 0.8, -1.5
    np.testing.assert_allclose(np.abs(spine.rows @ pose).sum(), 2.3)


def test_real_mhr_matches_the_palm_of_a_model_without_fingers():
    """Its fingers are not matched (those of SMPL are curled and cannot be posed), nor
    fitted; the palm is, or nothing would say how the hand is turned."""
    root = real_model_dir_or_skip("mhr/mhr_smpl_conversion/assets/smpl2mhr_mapping.npz")
    real_model_dir_or_skip("mhr/assets/lod1.npz")
    real_model_dir_or_skip(
        "SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl"
    )
    mhr = get_adapter("mhr", model_dir=root, part="body")
    smpl = get_adapter("smpl", model_dir=root, part="body")
    _, index = mhr.vertex_correspondence(smpl)
    model = mhr.model
    dominant = model.skin_indices[np.arange(model.num_vertices), model.skin_weights.argmax(1)]
    matched = np.zeros(model.num_vertices, dtype=bool)
    matched[index] = True
    assert matched[dominant == model.joint_index("r_wrist")].mean() > 0.9
    assert not matched[dominant == model.joint_index("r_index2")].any()

    pose = np.zeros(69)
    pose[3 * 19 : 3 * 20] = [0.9, 0.0, 0.0]  # the left wrist, turned about the forearm
    result = convert({"body_pose": pose}, src="smpl", dst="mhr", model_dir=root)
    names = model.parameter_names
    fingers = [i for i, n in enumerate(names) if n.startswith(("l_index", "r_index"))]
    assert not np.any(result.params["model_parameters"][:, fingers])
    back = convert(result.params, src="mhr", dst="smpl", model_dir=root)
    turned = np.linalg.norm(back.params["body_pose"][0, 3 * 19 : 3 * 20] - pose[3 * 19 : 3 * 20])
    assert turned < 0.5
