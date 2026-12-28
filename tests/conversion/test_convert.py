from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hand2hand.conversion import HAND_KEYPOINTS, convert, convertible_models, get_adapter
from hand2hand.conversion.base import FINGERS
from hand2hand.conversion.fit import (
    align_rigid,
    boundary_vertices,
    fit_keypoints,
    match_surface,
    shortest_rotations,
    vertex_normals,
)
from hand2hand.geometry import rigid_align
from hand2hand.models.gnm import GNM
from hand2hand.models.mano import MANO
from hand2hand.models.mhr import MHR, NUM_EXPRESSION, NUM_IDENTITY, NUM_MODEL_PARAMS
from hand2hand.models.nimble import NIMBLE
from hand2hand.models.piano import PIANO
from hand2hand.models.uhm import UHM
from hand2hand.models.umetrack import UmeTrack
from tests.conftest import real_model_dir_or_skip
from tests.models.test_gnm import make_dummy_gnm
from tests.models.test_mano import make_dummy_mano_dict
from tests.models.test_nimble import make_dummy_mano_vreg, make_dummy_nimble_dict
from tests.models.test_piano import make_dummy_piano_dict
from tests.models.test_uhm import make_dummy_uhm
from tests.models.test_umetrack import make_dummy_umetrack_dict


def make_dummy_mhr_hand_rig(seed: int = 0) -> MHR:
    """A small rig with MHR's naming: root, right wrist and five fingers (no real data)."""
    rng = np.random.default_rng(seed)
    joints = [("body_world", -1), ("root", 0), ("r_wrist", 1)]
    params = ["root_tx", "root_ty", "root_tz", "root_rx", "root_ry", "root_rz", "scale_r_hands"]
    entries = [(1, c, params.index(n), 10.0 if c < 3 else 1.0) for c, n in enumerate(params[:6])]
    entries.append((2, 6, 6, 1.0))
    for finger in FINGERS:
        for k, suffix in enumerate(("1", "2", "3", "_null")):
            joints.append((f"r_{finger}{suffix}", 2 if k == 0 else len(joints) - 1))
            j = len(joints) - 1
            params.append(f"scale_r_{finger}{suffix}_length")
            entries.append((j, 0, len(params) - 1, 1.0))
            for c, axis in ((3, "rx"), (4, "ry"), (5, "rz")) if k == 0 else ((5, "rz"),) * (k < 3):
                params.append(f"r_{finger}{suffix}_{axis}")
                entries.append((j, c, len(params) - 1, 1.0))
    n_joints = len(joints)
    params += [f"unused_{i}" for i in range(NUM_MODEL_PARAMS - len(params))]
    transform = np.zeros((n_joints * 7, NUM_MODEL_PARAMS + NUM_IDENTITY + NUM_EXPRESSION))
    for j, c, p, value in entries:
        transform[j * 7 + c, p] = value

    offsets = rng.normal(size=(n_joints, 3)) * 2.0 + (3.0, 0.0, 0.0)
    offsets[0] = 0.0
    prerotations = Rotation.random(n_joints, random_state=seed).as_quat()
    prerotations[0] = (0.0, 0.0, 0.0, 1.0)
    identity_state = np.tile((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0), (n_joints, 1))
    rig = {
        "joint_names": np.array([n for n, _ in joints]),
        "parameter_names": np.array(params),
        "joint_parents": np.array([p for _, p in joints]),
        "joint_offsets": offsets,
        "joint_prerotations": prerotations,
        "parameter_transform": transform,
        "inverse_bind_pose": identity_state,
    }
    lod = {
        "base_shape": rng.normal(size=(8, 3)),
        "shape_vectors": np.zeros((NUM_IDENTITY + NUM_EXPRESSION, 8, 3)),
        "faces": np.array([[0, 1, 2]]),
        "skin_indices": (np.arange(8) % n_joints)[:, None],
        "skin_weights": np.ones((8, 1)),
    }
    return MHR.from_arrays(rig, lod)


@pytest.fixture
def mano() -> MANO:
    return MANO.from_dict(make_dummy_mano_dict())


@pytest.fixture
def umetrack() -> UmeTrack:
    return UmeTrack.from_dict(make_dummy_umetrack_dict())


@pytest.fixture
def nimble() -> NIMBLE:
    return NIMBLE.from_dict(make_dummy_nimble_dict())


@pytest.fixture
def piano() -> PIANO:
    return PIANO.from_dict(make_dummy_piano_dict())


@pytest.fixture
def uhm() -> UHM:
    return UHM.from_dict(*make_dummy_uhm())


@pytest.fixture
def gnm() -> GNM:
    return GNM.from_arrays(make_dummy_gnm())


@pytest.fixture
def mhr() -> MHR:
    return make_dummy_mhr_hand_rig()


def _random_params(adapter, rng, batch=2, scale=0.3):
    x = adapter.default_params(batch)
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(batch, g.size)) * scale
    return x


def test_registry_lists_adapters():
    assert convertible_models() == [
        "anny",
        "gnm",
        "mano",
        "mhr",
        "nimble",
        "piano",
        "soma",
        "uhm",
        "umetrack",
    ]
    assert convertible_models("body") == ["anny", "gnm", "mhr", "smpl", "smplh", "smplx", "soma"]
    with pytest.raises(KeyError, match="No conversion"):
        convert(src="nope", dst="mano")
    with pytest.raises(KeyError, match="not supported"):
        convert(src="smpl", dst="mano", part="hand")


def test_rigid_align_recovers_motion():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(3, 21, 3))
    rotation = Rotation.random(3, random_state=1).as_matrix()
    shift = rng.normal(size=(3, 3))
    moved = np.einsum("bij,bnj->bni", rotation, points) + shift[:, None]
    got_r, got_t = rigid_align(points, moved)
    np.testing.assert_allclose(got_r, rotation, atol=1e-10)
    np.testing.assert_allclose(got_t, shift, atol=1e-10)


@pytest.mark.parametrize("name", ["mano", "mhr", "umetrack", "nimble", "piano", "uhm", "gnm"])
def test_adapter_contract(name, request):
    """21 keypoints, a round trip through the model's arguments, and apply_rigid."""
    adapter = get_adapter(request.getfixturevalue(name))
    rng = np.random.default_rng(0)
    x = _random_params(adapter, rng)
    kp = adapter.keypoints(x)
    assert kp.shape == (2, len(HAND_KEYPOINTS), 3)

    again = adapter.from_model_params(**adapter.to_model_params(x))
    np.testing.assert_allclose(adapter.keypoints(again), kp, atol=1e-12)

    rotation = Rotation.random(2, random_state=2).as_matrix()
    shift = rng.normal(size=(2, 3))
    moved = adapter.apply_rigid(x, rotation, shift)
    expected = np.einsum("bij,bnj->bni", rotation, kp) + shift[:, None]
    np.testing.assert_allclose(adapter.keypoints(moved), expected, atol=1e-9)
    for g in adapter.groups_with_role("pose", "shape"):
        np.testing.assert_array_equal(moved[g.name], x[g.name])


def test_adapter_keypoints_match_model_output(mano, mhr):
    rng = np.random.default_rng(0)
    adapter = get_adapter(mano)
    x = _random_params(adapter, rng)
    out = mano(**adapter.to_model_params(x), fingertips=True)
    names = mano.joint_names + ("index4", "middle4", "pinky4", "ring4", "thumb4")
    order = [names.index(n) for n in HAND_KEYPOINTS]
    np.testing.assert_allclose(adapter.keypoints(x), out.joints[:, order], atol=1e-12)

    adapter = get_adapter(mhr)
    x = _random_params(adapter, rng)
    out = mhr(**adapter.to_model_params(x))
    wrist = mhr.joint_index("r_wrist")
    np.testing.assert_allclose(adapter.keypoints(x)[:, 0], out.joints[:, wrist], atol=1e-12)
    tip = mhr.joint_index("r_pinky_null")
    np.testing.assert_allclose(adapter.keypoints(x)[:, -1], out.joints[:, tip], atol=1e-12)


def test_fit_recovers_keypoints_of_the_same_model(mhr):
    adapter = get_adapter(mhr)
    rng = np.random.default_rng(0)
    truth = _random_params(adapter, rng)
    goal = adapter.keypoints(truth)
    start = adapter.default_params(2)
    for g in adapter.groups_with_role("shape"):
        start[g.name] = truth[g.name]
    x = fit_keypoints(adapter, align_rigid(adapter, start, goal), goal)
    assert np.abs(adapter.keypoints(x) - goal).max() < 1e-3  # limited by the priors


def test_rotations_by_more_than_half_a_turn_are_fitted_again(mano):
    """A joint a whole turn away is the same pose, but the prior on its vector then pulls
    the wrong way: the fit goes on from the shortest vector."""
    adapter = get_adapter(mano)
    rng = np.random.default_rng(0)
    truth = _random_params(adapter, rng, scale=0.2)
    goal = adapter.keypoints(truth)
    turned = {k: np.array(v) for k, v in truth.items()}
    joint = turned["hand_pose"][0, 3:6]  # of the first frame only
    turned["hand_pose"][0, 3:6] = joint * (1 + 2 * np.pi / np.linalg.norm(joint))
    np.testing.assert_allclose(adapter.keypoints(turned), goal, atol=1e-9)

    short, far = shortest_rotations(adapter.groups, turned)
    assert far.tolist() == [True, False]
    np.testing.assert_allclose(short["hand_pose"], truth["hand_pose"], atol=1e-9)
    for name in ("global_orient", "transl", "betas"):
        np.testing.assert_array_equal(short[name], turned[name])
    assert np.linalg.norm(turned["hand_pose"][0, 3:6]) > np.pi  # the input is not changed

    x = fit_keypoints(adapter, turned, goal, ("global", "pose"))
    angles = np.linalg.norm(x["hand_pose"].reshape(2, -1, 3), axis=2)
    assert angles.max() < np.pi
    assert np.abs(adapter.keypoints(x) - goal).max() < 1e-3


def test_gnm_matches_the_base_of_the_thumb_along_its_first_bone(gnm):
    """GNM has the first joint of the thumb closer to the wrist than the other models."""
    adapter = get_adapter(gnm)
    rng = np.random.default_rng(0)
    x = _random_params(adapter, rng)
    joints = gnm(**adapter.to_model_params(x)).joints
    at = {n: gnm.joint_names.index(f"right_hand_thumb_{k}") for k, n in ((1, "first"), (2, "next"))}
    keypoints = adapter.keypoints(x)
    np.testing.assert_allclose(
        keypoints[:, HAND_KEYPOINTS.index("thumb1")],
        0.6 * joints[:, at["first"]] + 0.4 * joints[:, at["next"]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        keypoints[:, HAND_KEYPOINTS.index("thumb2")], joints[:, at["next"]], atol=1e-12
    )
    index = gnm.joint_names.index("right_hand_index_1")
    np.testing.assert_allclose(
        keypoints[:, HAND_KEYPOINTS.index("index1")], joints[:, index], atol=1e-12
    )


def test_convert_between_models(mano, mhr):
    rng = np.random.default_rng(0)
    params = {
        "hand_pose": rng.normal(size=(2, 45)) * 0.2,
        "global_orient": rng.normal(size=(2, 3)),
        "transl": rng.normal(size=(2, 3)),
    }
    result = convert(params, src=mano, dst=mhr, fit_shape=False)
    assert result.model is mhr
    assert result.errors.shape == (2, 21)
    assert result.params["model_parameters"].shape == (2, NUM_MODEL_PARAMS)
    # The dummy models are unrelated, so only check that the fit improves on its start.
    start = get_adapter(mhr)
    aligned = align_rigid(start, start.default_params(2), result.source_keypoints)
    start_error = np.linalg.norm(start.keypoints(aligned) - result.source_keypoints, axis=-1)
    assert result.errors.mean() < start_error.mean()

    back = convert(result.params, src=mhr, dst=mano)
    assert mano(**back.params).joints.shape == (2, 16, 3)
    np.testing.assert_allclose(back.source_keypoints, result.keypoints, atol=1e-12)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_progress_is_reported_and_stops_the_conversion(mano, mhr, backend):
    if backend == "torch":
        pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    params = {"hand_pose": rng.normal(size=(2, 45)) * 0.2, "betas": rng.normal(size=(2, 10))}
    seen = []
    result = convert(
        params, src=mano, dst=mhr, fit_surface=False, backend=backend,
        progress=lambda fraction, stage: seen.append((fraction, stage)),
    )  # fmt: skip
    fractions = [fraction for fraction, _ in seen]
    assert fractions[0] == 0.0 and fractions[-1] == 1.0
    assert fractions == sorted(fractions)  # it never goes back
    stages = list(dict.fromkeys(stage for _, stage in seen if stage))
    assert stages == ["shape", "pose"]
    # The same result as without anyone listening.
    quiet = convert(params, src=mano, dst=mhr, fit_surface=False, backend=backend)
    np.testing.assert_array_equal(
        result.params["model_parameters"], quiet.params["model_parameters"]
    )

    class Stop(Exception):
        pass

    def stop(fraction, stage):
        seen.append(fraction)
        if fraction > 0.2:
            raise Stop

    seen.clear()
    with pytest.raises(Stop):
        convert(params, src=mano, dst=mhr, fit_surface=False, backend=backend, progress=stop)
    assert max(seen) < 0.6  # stopped at its next step, not at the end


def test_shape_is_fitted_once_per_distinct_shape(mhr):
    adapter = get_adapter(mhr)
    rng = np.random.default_rng(0)
    truth = _random_params(adapter, rng, batch=3, scale=0.2)
    truth["scales"][:] = truth["scales"][0]
    result = convert(adapter.to_model_params(truth), src=mhr, dst=mhr)
    scales = get_adapter(mhr).from_model_params(**result.params)["scales"]
    np.testing.assert_array_equal(scales[0], scales[1])
    assert result.errors.max() < 2e-3


def test_side_mismatch_is_rejected(mano, mhr):
    with pytest.raises(ValueError, match="right hand"):
        get_adapter(mano, side="left")
    with pytest.raises(ValueError, match="left hand"):
        convert(src=mano, dst=MANO.from_dict(make_dummy_mano_dict(), side="left"))


def test_real_mano_to_mhr():
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    rng = np.random.default_rng(0)
    params = {
        "betas": rng.normal(size=(1, 10)),
        "hand_pose": rng.normal(size=(2, 6)),
        "use_pca": True,
        "global_orient": rng.normal(size=(2, 3)),
        "transl": rng.normal(size=(2, 3)) * 0.3,
    }
    result = convert(params, src="mano", dst="mhr", model_dir=root)
    assert result.errors.mean() < 2.5e-3
    no_shape = convert(params, src="mano", dst=result.model, fit_shape=False, model_dir=root)
    assert result.errors.mean() < no_shape.errors.mean()


def test_surface_helpers_on_a_tetrahedron_with_one_face_removed():
    vertices = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2]])  # outward; the face 1-2-3 is missing
    np.testing.assert_array_equal(boundary_vertices(faces, 4), [False, True, True, True])
    normals = vertex_normals(vertices, faces)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1.0)
    np.testing.assert_allclose(normals[0], -np.ones(3) / np.sqrt(3))

    points = np.array([[-0.001, -0.001, -0.001], [0.99, 0, 0], [0.001, 0.001, 0.001], [5.0, 5, 5]])
    point_normals = np.array([normals[0], normals[1], -normals[0], normals[0]])
    kept, index, matched_normals = match_surface(points, point_normals, vertices, faces)
    # Kept: the first. Dropped: on the open edge, facing the other way, too far.
    np.testing.assert_array_equal(kept, [True, False, False, False])
    np.testing.assert_array_equal(index, [0])
    np.testing.assert_allclose(matched_normals, normals[[0]])


def test_adapter_surfaces_match_the_models(mano, mhr):
    rng = np.random.default_rng(0)
    adapter = get_adapter(mano)
    x = _random_params(adapter, rng)
    out = mano(**adapter.to_model_params(x))
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-12)
    np.testing.assert_allclose(
        adapter.surface_vertices(x, np.array([3, 1])), out.vertices[:, [3, 1]], atol=1e-12
    )
    assert adapter.surface_faces is mano.faces

    adapter = get_adapter(mhr)
    x = _random_params(adapter, rng)
    out = mhr(**adapter.to_model_params(x))
    wrist = mhr.joint_index("r_wrist")
    in_hand = mhr.skin_indices[:, 0] >= wrist  # the dummy rig ends with the right hand
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices[:, in_hand], atol=1e-12)


def test_real_surface_fit_reduces_the_thickness_bias():
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    params = {"betas": [2.0], "hand_pose": [0.5, -0.5], "use_pca": True}
    plain = convert(params, src="mano", dst="mhr", fit_surface=False, model_dir=root)
    fitted = convert(params, src="mano", dst=plain.model, model_dir=root)  # the default
    assert plain.surface_error is None
    assert fitted.surface_error[0] < 2e-3
    assert np.abs(fitted.params["identity"][0, 40:]).max() > 0.1
    np.testing.assert_array_equal(plain.params["identity"], 0.0)
    assert fitted.errors.mean() < 3.5e-3
    # Keypoints alone leave the thickness open: the hand comes out too thick or too thin.
    bias = [abs(r.evaluate().thickness_bias[0]) for r in (plain, fitted)]
    assert bias[1] < 0.3e-3 < bias[0]


def test_real_shape_keeps_the_volume_of_the_source():
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    real_model_dir_or_skip("umetrack/generic_hand_model.json")
    rng = np.random.default_rng(0)
    params = {"betas": rng.normal(size=10), "hand_pose": rng.normal(size=45) * 0.2}
    for dst in ("mhr", "umetrack"):
        result = convert(params, src="mano", dst=dst, model_dir=root).evaluate()
        ratio = result.volume_target[0] / result.volume_source[0]
        assert 0.92 < ratio < 1.08, (dst, ratio)
        back = convert(None, src=dst, dst="mano", model_dir=root).evaluate()
        ratio = back.volume_target[0] / back.volume_source[0]
        assert 0.92 < ratio < 1.08, (dst, ratio)


def test_surfaces_that_cannot_be_matched_fall_back_to_keypoints(mano, mhr):
    rng = np.random.default_rng(0)
    params = {"betas": rng.normal(size=(1, 10)), "hand_pose": rng.normal(size=(1, 45)) * 0.2}
    # The dummy models are unrelated: their surfaces do not overlap.
    with pytest.raises(ValueError, match="do not overlap"):
        convert(params, src=mano, dst=mhr, fit_surface=True)
    default = convert(params, src=mano, dst=mhr)
    plain = convert(params, src=mano, dst=mhr, fit_surface=False)
    assert default.surface_error is None
    np.testing.assert_array_equal(
        default.params["model_parameters"], plain.params["model_parameters"]
    )


def test_shape_prior_is_stronger_when_only_keypoints_are_fitted(mano):
    adapter = get_adapter(mano)
    betas = next(g for g in adapter.groups if g.name == "betas")
    assert betas.prior_keypoints > betas.prior
    rng = np.random.default_rng(0)
    goal = adapter.keypoints(adapter.default_params(1)) * 1.05 + rng.normal(size=(1, 21, 3)) * 2e-3
    start = align_rigid(adapter, adapter.default_params(1), goal)
    strong = fit_keypoints(adapter, start, goal, ("global", "pose", "shape"))
    adapter.groups = tuple(replace(g, prior_keypoints=None) for g in adapter.groups)
    weak = fit_keypoints(adapter, start, goal, ("global", "pose", "shape"))
    assert np.linalg.norm(strong["betas"]) < np.linalg.norm(weak["betas"])


def test_umetrack_adapter_matches_the_model(umetrack):
    rng = np.random.default_rng(0)
    adapter = get_adapter(umetrack)
    x = _random_params(adapter, rng)
    x["hand_scale"] = 1.0 + 0.2 * rng.random((2, 1))
    out = umetrack(**adapter.to_model_params(x))
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-12)
    names = umetrack.joint_names
    pairs = {
        "wrist": "wrist",
        "thumb2": "thumb_intermediate",
        "thumb4": "thumb_tip",
        "index1": "index_proximal",
        "pinky3": "pinky_distal",
    }
    for keypoint, landmark in pairs.items():
        np.testing.assert_allclose(
            adapter.keypoints(x)[:, HAND_KEYPOINTS.index(keypoint)],
            out.joints[:, names.index(landmark)],
            atol=1e-12,
        )
    # A wrist transform gives the same hand as the rotation and translation it is made of.
    wrist = umetrack.wrist_transform(x["global_orient"], x["transl"])
    again = adapter.from_model_params(
        joint_angles=x["joint_angles"], hand_scale=x["hand_scale"], wrist_transform=wrist
    )
    np.testing.assert_allclose(adapter.keypoints(again), adapter.keypoints(x), atol=1e-10)


def test_convert_to_and_from_umetrack(mano, umetrack):
    params = {
        "joint_angles": np.full(20, 0.2),
        "global_orient": [0.1, 0.5, -0.3],
        "hand_scale": 1.1,
    }
    result = convert(params, src=umetrack, dst=mano)
    assert mano(**result.params).joints.shape == (1, 16, 3)
    back = convert(result.params, src=mano, dst=umetrack)
    assert umetrack(**back.params).vertices.shape[0] == 1
    assert back.params["hand_scale"].shape == (1,)


def test_real_umetrack_conversions():
    root = real_model_dir_or_skip("umetrack/generic_hand_model.json")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    params = {"joint_angles": np.linspace(0.0, 0.6, 20), "global_orient": [0.3, -0.4, 0.2]}
    to_mhr = convert(params, src="umetrack", dst="mhr", model_dir=root)
    assert to_mhr.errors.mean() < 1.5e-3  # MHR can take the proportions of the UmeTrack hand
    # UmeTrack only has a uniform scale, so its fingers cannot take another hand's proportions.
    back = convert(to_mhr.params, src=to_mhr.model, dst="umetrack", model_dir=root)
    assert back.errors.mean() < 1.5e-3
    np.testing.assert_allclose(back.params["hand_scale"], 1.0, atol=0.02)


def test_fit_to_mano_does_not_twist_the_fingers():
    """Keypoints barely depend on the twist of a finger about its own bone: the prior of
    the MANO adapter keeps a fit from turning the fingers so."""
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("umetrack/generic_hand_model.json")
    import hand2hand.conversion.mano as mano_adapter

    mano = MANO(side="right", model_dir=root)
    adapter = get_adapter(mano)
    penalty = adapter.groups_with_role("pose")[0].penalty
    assert penalty.shape == (15, 45)
    axes = penalty.reshape(15, 15, 3) / mano_adapter.TWIST_PRIOR
    np.testing.assert_allclose(np.linalg.norm(axes[np.arange(15), np.arange(15)], axis=1), 1.0)
    # The first joint of the index finger turns about the bone towards the second one.
    joints = mano(flat_hand_mean=True).joints[0]
    bone = joints[2] - joints[1]
    np.testing.assert_allclose(axes[0, 0], bone / np.linalg.norm(bone), atol=1e-6)

    rng = np.random.default_rng(0)
    params = {"hand_pose": rng.normal(size=(4, 45)) * 0.25, "flat_hand_mean": True}
    other = convert(params, src=mano, dst="umetrack", model_dir=root)
    back = convert(other.params, src="umetrack", dst=mano, model_dir=root)
    twist = np.abs(back.params["hand_pose"] @ (penalty / mano_adapter.TWIST_PRIOR).T)
    assert np.degrees(twist.max()) < 10
    assert back.errors.mean() < 5e-3


def test_nimble_adapter_matches_the_model(nimble):
    rng = np.random.default_rng(0)
    adapter = get_adapter(nimble)
    x = _random_params(adapter, rng)
    out = nimble(**adapter.to_model_params(x), mano_joints=True)
    np.testing.assert_allclose(adapter.keypoints(x), out.joints, atol=1e-12)
    # The surface is the skin without the vertices that no triangle uses.
    used = np.unique(nimble.faces)
    assert used.size < nimble.num_vertices
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices[:, used], atol=1e-12)
    np.testing.assert_array_equal(used[adapter.surface_faces], nimble.faces)
    some = np.array([3, 0, 7])
    np.testing.assert_allclose(
        adapter.surface_vertices(x, some), out.vertices[:, used[some]], atol=1e-12
    )

    # Every way of giving the pose and the shape to the model.
    betas = rng.normal(size=(2, 20))
    cases = [
        {"hand_pose": rng.normal(size=(2, 12)), "use_pca": True},
        {"hand_pose": rng.normal(size=(2, 57)) * 0.3},
        {"hand_pose": rng.normal(size=(2, 57)) * 0.3, "flat_hand_mean": True},
        {"hand_pose": rng.normal(size=(2, 30)) * 0.1, "use_pca": True, "normalized": False},
        {"betas": betas[:, :8] * 30.0, "normalized": False},
        {
            "hand_pose": Rotation.random(19, random_state=1).as_matrix(),
            "global_orient": Rotation.random(random_state=2).as_matrix(),
            "pose_format": "matrix",
        },
    ]
    for case in cases:
        case = {"betas": betas, **case}
        expected = nimble(**case, mano_joints=True)
        x = adapter.from_model_params(**case, mesh="all")
        np.testing.assert_allclose(adapter.keypoints(x), expected.joints, atol=1e-9)
        again = nimble(**adapter.to_model_params(x))
        np.testing.assert_allclose(again.vertices, expected.vertices, atol=1e-9)

    left = get_adapter(NIMBLE.from_dict(make_dummy_nimble_dict(), side="left"))
    assert left.side == "left"
    twist, mirrored = adapter.groups[2].penalties["twist"], left.groups[2].penalties["twist"]
    np.testing.assert_allclose(mirrored.rows, twist.rows, atol=1e-12)  # the same pose
    with pytest.raises(ValueError, match="left hand"):
        get_adapter(left.model, side="right")


def test_convert_to_and_from_nimble(mano, nimble):
    params = {"hand_pose": np.full(57, 0.1), "betas": np.full(20, 0.3), "transl": [0.1, 0, 0]}
    result = convert(params, src=nimble, dst=mano, fit_surface=False)
    assert mano(**result.params).joints.shape == (1, 16, 3)
    back = convert(result.params, src=mano, dst=nimble, fit_surface=False)
    assert nimble(**back.params).vertices.shape == (1, nimble.num_vertices, 3)
    assert back.keypoint_names == HAND_KEYPOINTS


def test_nimble_knows_its_skin_in_the_topology_of_mano(nimble):
    mano = MANO.from_dict(make_dummy_mano_dict(n_verts=778))
    adapter = get_adapter(nimble)
    assert adapter.correspondence_to(get_adapter(mano)) is None  # without the file
    model = NIMBLE.from_dict(make_dummy_nimble_dict(), mano_data=make_dummy_mano_vreg(count=778))
    adapter = get_adapter(model)
    matrix, index = adapter.correspondence_to(get_adapter(mano))
    x = _random_params(adapter, np.random.default_rng(1), batch=1)
    expected = model.mano_vertices(model(**adapter.to_model_params(x)).vertices)[0]
    np.testing.assert_allclose(matrix @ adapter.surface_vertices(x)[0], expected, atol=1e-12)
    np.testing.assert_array_equal(index, np.arange(778))
    small = MANO.from_dict(make_dummy_mano_dict())  # not the MANO mesh
    assert adapter.correspondence_to(get_adapter(small)) is None


def test_closest_points_on_triangles():
    from hand2hand.conversion.nimble import closest_on_triangles

    triangle = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    points = np.array(
        [[0.2, 0.3, 0.5], [0.5, -1.0, 0.0], [-1.0, -1.0, 2.0], [1.0, 1.0, 0.0], [3.0, -0.5, 0.0]]
    )
    expected = np.array(
        [[0.5, 0.2, 0.3], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 1.0, 0.0]]
    )  # above the inside, beside an edge, beyond a corner, beside the long edge, beyond a corner
    bary = closest_on_triangles(points, np.broadcast_to(triangle, (5, 3, 3)))
    np.testing.assert_allclose(bary, expected, atol=1e-12)


def test_nimble_places_its_skin_on_mano(nimble):
    """The correspondence from MANO is derived from the one to MANO."""
    mano = get_adapter(MANO.from_dict(make_dummy_mano_dict(n_verts=778)))
    assert get_adapter(nimble).vertex_correspondence(mano) is None  # without the file
    model = NIMBLE.from_dict(make_dummy_nimble_dict(), mano_data=make_dummy_mano_vreg(count=778))
    adapter = get_adapter(model)
    matrix, index = adapter.vertex_correspondence(mano)
    assert matrix.shape == (adapter.surface_vertices(adapter.default_params(1)).shape[1], 778)
    assert len(np.unique(index)) == len(index) and (np.diff(matrix.indptr)[index] <= 3).all()
    np.testing.assert_allclose(np.asarray(matrix.sum(axis=1)).ravel()[index], 1.0, atol=1e-9)
    assert adapter.vertex_correspondence(mano) is adapter.vertex_correspondence(mano)  # kept
    small = get_adapter(MANO.from_dict(make_dummy_mano_dict()))  # not the MANO mesh
    assert adapter.vertex_correspondence(small) is None


def test_real_nimble_conversions():
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_DICT_9137.pkl")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    rng = np.random.default_rng(0)
    params = {
        "hand_pose": rng.normal(size=45) * 0.25,
        "betas": rng.normal(size=10),
        "global_orient": [0.3, -0.4, 0.2],
        "flat_hand_mean": True,
    }
    # Vertex to vertex, by the place of the skin on the surface of MANO.
    to_nimble = convert(params, src="mano", dst="nimble", model_dir=root)
    assert to_nimble.errors.mean() < 5e-3
    assert to_nimble.evaluate().surface_distance < 1.5e-3
    # Back through the skin in the topology of MANO, which the model provides.
    back = convert(to_nimble.params, src=to_nimble.model, dst="mano", model_dir=root)
    assert back.errors.mean() < 5e-3
    assert back.evaluate().surface_distance < 3e-3


@pytest.mark.parametrize("side", ["right", "left"])
def test_real_nimble_skin_on_mano(side):
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_MANO_VREG.pkl")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    nimble = get_adapter(NIMBLE(side=side, model_dir=root))
    mano = get_adapter(MANO(side=side, model_dir=root))
    matrix, index = nimble.vertex_correspondence(mano)
    assert 0.8 * matrix.shape[0] < len(index) < matrix.shape[0]  # all but the wrist
    # A hand in another pose and shape: through the topology of MANO and back.
    x = _random_params(nimble, np.random.default_rng(5), batch=1)
    skin = nimble.surface_vertices(x)[0]
    back = matrix[index] @ (nimble.correspondence_to(mano)[0] @ skin)
    error = np.linalg.norm(back - skin[index], axis=1)
    assert error.mean() < 1.5e-3 and np.percentile(error, 95) < 4e-3


def test_piano_is_fitted_on_keypoints_alone(piano, mano):
    """A model of the bones has no surface: conversion and evaluation go without one."""
    adapter = get_adapter(piano)
    assert not adapter.has_surface and get_adapter(mano).has_surface
    x = _random_params(adapter, np.random.default_rng(1), batch=1)
    out = piano(**adapter.to_model_params(x))
    names = ("carpal", "met1", "pro1", "dis1", "dis1_end", "pro2", "int2", "dis2", "dis2_end")
    joints = [piano.joint_names.index(n) for n in names]
    np.testing.assert_allclose(adapter.keypoints(x)[:, :9], out.joints[:, joints], atol=1e-12)

    params = {"hand_pose": np.full(45, 0.1), "betas": np.zeros(10)}
    result = convert(params, src=mano, dst=piano)  # the surface is left out by itself
    assert piano(**result.params).vertices.shape == (1, piano.num_vertices, 3)
    with pytest.raises(NotImplementedError, match="surface"):
        convert(params, src=mano, dst=piano, fit_surface=True)
    back = convert(result.params, src=piano, dst=mano)
    assert back.errors.shape[0] == 1
    metrics = result.evaluate()
    assert np.isfinite(metrics.mpjpe).all() and np.isfinite(metrics.reprojection_error).all()
    assert np.isnan(metrics.surface_distance).all() and np.isnan(metrics.volume_iou).all()
    assert np.isnan(metrics.silhouette_iou).all()


def test_uhm_keypoints_and_surface_follow_the_model(uhm):
    adapter = get_adapter(uhm)
    x = _random_params(adapter, np.random.default_rng(2))
    out = uhm(**adapter.to_model_params(x))
    names = ("wrist", "thumb1", "thumb4", "pinky1", "pinky4")
    joints = [uhm.joint_names.index(n) for n in names]
    at = [adapter.keypoint_names.index(n) for n in names]
    np.testing.assert_allclose(adapter.keypoints(x)[:, at], out.joints[:, joints], atol=1e-12)
    # The surface leaves the forearm out, and a part of it is computed on its own.
    ids = adapter._surface_ids
    assert 0 < len(ids) < uhm.num_vertices
    forearm = uhm.joint_names.index("forearm")
    assert (uhm.weights[ids, forearm] <= 0.5).all()
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices[:, ids], atol=1e-12)
    part = np.array([3, 0, 5])
    np.testing.assert_allclose(
        adapter.surface_vertices(x, part), out.vertices[:, ids[part]], atol=1e-12
    )


def test_real_uhm_conversions():
    root = real_model_dir_or_skip("uhm/ckpt.pth")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    rng = np.random.default_rng(0)
    params = {
        "hand_pose": rng.normal(size=45) * 0.25,
        "betas": rng.normal(size=10),
        "global_orient": [0.3, -0.4, 0.2],
        "flat_hand_mean": True,
    }
    to_uhm = convert(params, src="mano", dst="uhm", model_dir=root)
    assert to_uhm.errors.mean() < 5e-3
    assert to_uhm.evaluate().surface_distance < 3.5e-3
    assert np.abs(to_uhm.params["id_code"]).max() < 4  # codes of a normal distribution
    back = convert(to_uhm.params, src=to_uhm.model, dst="mano", model_dir=root)
    assert back.errors.mean() < 6e-3
    assert back.evaluate().surface_distance < 3.5e-3


def test_real_piano_conversions():
    root = real_model_dir_or_skip("piano/piano_model/PIANO_RIGHT_dict.pkl")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    rng = np.random.default_rng(0)
    params = {
        "hand_pose": rng.normal(size=45) * 0.25,
        "betas": rng.normal(size=10),
        "global_orient": [0.3, -0.4, 0.2],
        "flat_hand_mean": True,
    }
    to_piano = convert(params, src="mano", dst="piano", model_dir=root)
    assert to_piano.errors.mean() < 5e-3
    assert np.abs(to_piano.params["betas"]).max() < 1500  # raw coefficients, in the hundreds
    back = convert(to_piano.params, src="piano", dst="mano", model_dir=root)
    assert back.errors.mean() < 5e-3
