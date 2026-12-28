"""Anny hand and body: the wrapper around the official ``anny`` package.

There is no dummy model: the forward pass is that of ``anny``. The tests run when the
package is installed (``hand2hand[anny]``); its assets come with it. The first run builds
the models from them, which takes a few minutes; later runs use the cache of ``anny``.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip("torch")
anny = pytest.importorskip("anny")

import hand2hand  # noqa: E402
from hand2hand.conversion import convert, convertible_models, get_adapter  # noqa: E402
from hand2hand.models.anny import Anny, AnnyBody, AnnyHand  # noqa: E402

PHENOTYPES = ("gender", "age", "muscle", "weight", "height", "proportions", "cupsize",
              "firmness", "african", "asian", "caucasian")  # fmt: skip


@pytest.fixture(scope="module")
def model() -> Anny:
    return Anny(side="right")


@pytest.fixture(scope="module")
def body() -> Anny:
    return Anny(part="body")


def random_params(model: Anny, batch: int = 3, seed: int = 0, pose: float = 0.2) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "phenotype": rng.uniform(0, 1, size=(batch, len(model.phenotype_labels))),
        model.pose_name: rng.normal(size=(batch, model.pose_size)) * pose,
        "global_orient": rng.normal(size=(batch, 3)) * 0.5,
        "transl": rng.normal(size=(batch, 3)),
    }


def _official(layer, model: Anny, params: dict):
    """The same parameters given to ``anny`` itself: the root is moved by its delta, which
    is expressed in its reference frame."""
    batch = params["transl"].shape[0]
    frame = layer.reference_bone_orientations[0].numpy()
    deltas = np.tile(np.eye(4), (batch, len(model.joint_names), 1, 1))
    pose = params[model.pose_name].reshape(-1, 3)
    deltas[:, 1:, :3, :3] = Rotation.from_rotvec(pose).as_matrix().reshape(batch, -1, 3, 3)
    turn = Rotation.from_rotvec(params["global_orient"]).as_matrix()
    deltas[:, 0, :3, :3] = frame @ turn @ frame.T
    deltas[:, 0, :3, 3] = params["transl"] @ frame.T
    return layer(
        pose_parameters=torch.as_tensor(deltas),
        phenotype_kwargs=torch.as_tensor(params["phenotype"]),
    )


def test_output_is_a_hand_in_metres_with_the_root_at_transl(model):
    out = model()
    assert out.vertices.shape == (1, model.num_vertices, 3)
    assert out.joints.shape == (1, len(model.joint_names), 3) == (1, 21, 3)
    assert out.vertices.dtype == np.float64 and out.faces.max() == model.num_vertices - 1
    np.testing.assert_allclose(out.joints[0, 0], 0.0, atol=1e-12)
    span = np.ptp(out.vertices[0], axis=0)
    assert 0.12 < span.max() < 0.25  # the length of a hand, along y
    assert span.argmax() == 1
    params = random_params(model)
    np.testing.assert_allclose(model(**params).joints[:, 0], params["transl"], atol=1e-12)
    assert model.pose_size == 60 and model.phenotype_labels == PHENOTYPES
    assert model.parents[0] == -1 and (model.parents[1:] < np.arange(1, 21)).all()


def test_matches_the_official_model(model):
    layer = anny.Anny(
        rig="anny-hand.R", topology="hand.R", phenotypes="all", skinning_method="lbs"
    ).double()
    params = random_params(model)
    out = model(**params)
    official = _official(layer, model, params)
    np.testing.assert_allclose(out.vertices, official["vertices"].numpy(), atol=1e-12)
    np.testing.assert_allclose(out.joints, official["bone_poses"][:, :, :3, 3].numpy(), atol=1e-12)


def test_phenotypes_are_given_by_position_or_by_name(model):
    values = np.full((2, len(PHENOTYPES)), 0.5)
    values[:, 1] = (0.1, 0.9)
    by_position = model(phenotype=values)
    by_name = model(phenotype={"age": np.array([0.1, 0.9])})
    np.testing.assert_allclose(by_name.vertices, by_position.vertices, atol=1e-12)
    # Age changes the size of the hand; values that are left out are 0.5.
    assert np.abs(by_name.vertices[0] - by_name.vertices[1]).max() > 0.01
    np.testing.assert_allclose(model(phenotype=[0.5, 0.5]).vertices, model().vertices, atol=1e-12)
    # Without extrapolation, a value beyond its range is the same as the end of the range.
    low, high = model.phenotype_ranges["age"]
    assert (low, high) == (pytest.approx(-1 / 3), 1.0)
    np.testing.assert_allclose(
        model(phenotype={"age": 1.5}).vertices, model(phenotype={"age": 1.0}).vertices, atol=1e-12
    )
    with pytest.raises(ValueError, match="Unknown"):
        model(phenotype={"size": 1.0})
    with pytest.raises(ValueError, match="at most"):
        model(phenotype=np.zeros(12))
    with pytest.raises(TypeError):
        model(body_pose=np.zeros(3))


def test_batches_give_the_same_as_one_frame_at_a_time(model):
    params = random_params(model)
    together = model(**params)
    for i in range(3):
        alone = model(**{k: v[i] for k, v in params.items()})
        np.testing.assert_allclose(alone.vertices[0], together.vertices[i], atol=1e-12)
    joints, vertices = model.evaluate(
        params["phenotype"], pose=params["hand_pose"], index=np.arange(0, model.num_vertices, 7)
    )
    whole = model(phenotype=params["phenotype"], hand_pose=params["hand_pose"])
    np.testing.assert_allclose(vertices, whole.vertices[:, ::7], atol=1e-12)
    assert model.evaluate(vertices=False)[1] is None


def test_torch_model_matches_numpy_and_has_gradients(model):
    twin = model.to("torch")
    assert twin.backend == "torch" and model.backend == "numpy"
    params = random_params(model, batch=2)
    tensors = {
        k: torch.tensor(v, dtype=torch.float32, requires_grad=True) for k, v in params.items()
    }
    out = twin(**tensors)
    assert torch.is_tensor(out.vertices) and out.vertices.dtype == torch.float32
    np.testing.assert_allclose(out.vertices.detach().numpy(), model(**params).vertices, atol=1e-5)
    out.vertices.square().sum().backward()
    assert all(t.grad is not None and t.grad.abs().sum() > 0 for t in tensors.values())
    exact = model.to("torch", dtype=torch.float64)(
        **{k: torch.tensor(v) for k, v in params.items()}
    )
    np.testing.assert_allclose(exact.vertices.numpy(), model(**params).vertices, atol=1e-12)


def test_left_hand_mirrors_the_right(model):
    left = Anny(side="left")
    mirrored = model().joints[0] * (-1, 1, 1)
    np.testing.assert_allclose(left().joints[0], mirrored, atol=1e-6)
    assert left.side == "left" and left.joint_names[1] == "wrist.L"


def test_local_changes_are_optional_and_mostly_act_elsewhere(model):
    assert model.local_change_labels == () and model.local_changes_in_use.shape == (0,)
    detailed = Anny(side="right", local_changes="all")
    used = detailed.local_changes_in_use
    names = [n for n, u in zip(detailed.local_change_labels, used) if u]
    assert "r-hand-fingers-length-incr" in names and "l-hand-fingers-length-incr" not in names
    assert 0 < used.sum() < len(used) == 256
    np.testing.assert_allclose(detailed().vertices, model().vertices, atol=1e-9)
    longer = detailed(local_changes={"r-hand-fingers-length-incr": 1.0})
    assert np.abs(longer.vertices - model().vertices).max() > 1e-3
    unused = detailed.local_change_labels[int(np.argmin(used))]
    np.testing.assert_allclose(
        detailed(local_changes={unused: 1.0}).vertices, model().vertices, atol=1e-9
    )


def test_adapter_agrees_with_the_model(model):
    adapter = get_adapter(model)
    forward = set(inspect.signature(model.forward).parameters) - {"self", "pose"}
    assert forward <= set(inspect.signature(adapter.from_model_params).parameters)
    rng = np.random.default_rng(0)
    x = adapter.default_params(2)
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(2, g.size)) * 0.2
    params = adapter.to_model_params(x)
    assert params["hand_pose"].shape == (2, 60) and params["phenotype"].shape == (2, 11)
    np.testing.assert_allclose(adapter.surface_vertices(x), model(**params).vertices, atol=1e-12)
    # The parameters of the model come back as they were given.
    again = adapter.to_model_params(adapter.from_model_params(**params))
    for name, value in params.items():
        np.testing.assert_allclose(again[name], value, atol=1e-12)
    rotation = Rotation.random(2, random_state=1).as_matrix()
    translation = rng.normal(size=(2, 3))
    before = adapter.keypoints(x)
    after = adapter.keypoints(adapter.apply_rigid(x, rotation, translation))
    expected = np.einsum("bij,bkj->bki", rotation, before) + translation[:, None]
    np.testing.assert_allclose(after, expected, atol=1e-9)
    # The keypoints run from the wrist along each finger to a vertex at its tip.
    rest = dict(zip(adapter.keypoint_names, adapter.keypoints(adapter.default_params())[0]))
    np.testing.assert_allclose(rest["wrist"], 0.0, atol=1e-12)
    for finger in ("thumb", "index", "middle", "ring", "pinky"):
        reach = [np.linalg.norm(rest[f"{finger}{k}"]) for k in (1, 2, 3, 4)]
        assert reach == sorted(reach) and reach[3] - reach[2] > 0.01

    twin = adapter.to("torch")
    tensors = {k: twin.asarray(v).requires_grad_(True) for k, v in x.items()}
    keypoints = twin.keypoints(tensors)
    np.testing.assert_allclose(keypoints.detach().numpy(), before, atol=1e-12)
    keypoints.sum().backward()
    assert all(tensors[g.name].grad is not None for g in adapter.groups)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_converting_anny_to_itself_recovers_the_keypoints(model, backend):
    assert "anny" in convertible_models("hand")
    params = random_params(model, batch=2, seed=3)
    # The build of the person is fitted (muscle, weight, height, proportions) ...
    params["phenotype"][:] = (0.5, 0.5, 0.3, 0.6, 0.7, 0.4, 0.5, 0.5, 0.5, 0.5, 0.5)
    result = convert(params, src=model, dst=model, backend=backend)
    assert result.errors.max() < 2e-3  # the priors keep it from being exact
    found = result.params["phenotype"]
    assert found.shape == (2, 11) and found.min() >= 0 and found.max() <= 1
    assert abs(found[0, 4] - 0.7) < 0.1
    # ... and who it is stays as given: gender, age, and the rest.
    kept = [0, 1, 6, 7, 8, 9, 10]
    assert np.all(found[:, kept] == 0.5)
    older = {"phenotype": {"age": 0.9, "gender": 0.2}}
    result = convert(params, src=model, dst=model, backend=backend, init=older)
    np.testing.assert_allclose(result.params["phenotype"][:, :2], [[0.2, 0.9]] * 2)


def test_gender_is_that_of_a_male_or_female_source_model(model):
    from types import SimpleNamespace

    adapter = get_adapter(model)
    assert [g.size for g in adapter.groups if g.name == "phenotype"] == [4]
    x = adapter.default_params(2)
    for gender, value in (("male", 0.0), ("female", 1.0), ("neutral", 0.5), (None, 0.5)):
        source = SimpleNamespace(model=SimpleNamespace(gender=gender))
        started = adapter.to_model_params(adapter.init_from(x, source, {}))
        assert np.all(started["phenotype"][:, 0] == value)
        assert np.all(started["phenotype"][:, 1:] == 0.5)


def test_converts_to_and_from_real_mano(model):
    from tests.conftest import real_model_dir_or_skip

    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    rng = np.random.default_rng(0)
    params = {
        "hand_pose": rng.normal(size=(2, 45)) * 0.2,
        "betas": np.tile(rng.normal(size=(1, 10)), (2, 1)),
        "flat_hand_mean": True,
    }
    there = convert(params, src="mano", dst=model, model_dir=root, backend="torch")
    assert there.errors.mean() < 0.004
    assert there.surface_error is not None and there.surface_error.max() < 0.002
    back = convert(there.params, src=model, dst="mano", model_dir=root, backend="torch")
    assert back.errors.mean() < 0.004


# --- body ---------------------------------------------------------------------------------


def test_anny_is_a_hand_or_a_body(model, body):
    assert isinstance(model, AnnyHand) and isinstance(body, AnnyBody)
    assert (model.part, body.part) == ("hand", "body")
    assert (model.pose_name, body.pose_name) == ("hand_pose", "body_pose")
    assert isinstance(hand2hand.load_model("anny", side="left"), AnnyHand)
    assert "anny" in hand2hand.available_models()
    with pytest.raises(ValueError):
        Anny(part="face")
    with pytest.raises(ValueError):
        Anny(side="middle")


def test_body_stands_along_z_with_the_root_at_the_origin(body):
    out = body()
    assert out.vertices.shape == (1, body.num_vertices, 3) and len(body.joint_names) == 104
    np.testing.assert_allclose(out.joints[0, 0], 0.0, atol=1e-12)
    span = np.ptp(out.vertices[0], axis=0)
    assert 1.4 < span[2] < 2.0 and span.argmax() == 2
    at = lambda name: out.joints[0, body.joint_names.index(name)]  # noqa: E731
    assert at("head")[2] > at("root")[2] > at("foot.L")[2]
    assert at("wrist.L")[0] > 0 > at("wrist.R")[0]  # it faces -y
    taller = body(phenotype={"height": 1.0})
    assert np.ptp(taller.vertices[0, :, 2]) > span[2] + 0.05


def test_body_matches_the_official_model(body):
    layer = anny.Anny(phenotypes="all", skinning_method="lbs").double()
    params = random_params(body, batch=2, pose=0.1)
    out = body(**params)
    official = _official(layer, body, params)
    np.testing.assert_allclose(out.vertices, official["vertices"].numpy(), atol=1e-12)
    np.testing.assert_allclose(out.joints, official["bone_poses"][:, :, :3, 3].numpy(), atol=1e-12)


def test_body_has_facial_actions_when_asked_for(body):
    assert body.facial_action_labels == ()
    face = Anny(part="body", facial_actions=["jawOpen", "eyeBlinkLeft"])
    assert face.facial_action_labels == ("eyeBlinkLeft", "jawOpen")  # in the order of anny
    moved = np.abs(face(facial_actions={"jawOpen": 1.0}).vertices - body().vertices)[0].max(axis=1)
    below = body().vertices[0, :, 2] < 0.2  # 20 cm above the root
    assert moved.max() > 5e-3 and moved[below].max() < 1e-9


def test_body_adapter_agrees_with_the_model(body):
    adapter = get_adapter(body, part="body")
    assert adapter.has_fingers and "left_index1" in adapter.keypoint_names
    assert "anny" in convertible_models("body")
    rng = np.random.default_rng(0)
    x = adapter.default_params(2)
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(2, g.size)) * 0.1
    params = adapter.to_model_params(x)
    np.testing.assert_allclose(adapter.surface_vertices(x), body(**params).vertices, atol=1e-12)
    # The toes, the eyes and the middle of the neck are not fitted: they stay as given.
    names = body.joint_names[1:]
    pose = params["body_pose"].reshape(2, -1, 3)
    kept = np.array([np.all(pose[:, b] == 0) for b in range(len(names))])
    assert {"toe1-1.L", "eye.R", "neck02", "neck03"} <= {n for n, k in zip(names, kept) if k}
    assert {"neck01", "head", "spine05", "spine03", "spine01", "clavicle.L", "upperarm01.L",
            "lowerleg01.R", "foot.R", "wrist.L", "finger2-1.L"} <= {
        n for n, k in zip(names, kept) if not k
    }  # fmt: skip
    rotation = Rotation.random(2, random_state=1).as_matrix()
    translation = rng.normal(size=(2, 3))
    before = adapter.keypoints(x)
    after = adapter.keypoints(adapter.apply_rigid(x, rotation, translation))
    expected = np.einsum("bij,bkj->bki", rotation, before) + translation[:, None]
    np.testing.assert_allclose(after, expected, atol=1e-9)
    # The points on the surface are where their names say, in the rest pose (z is up and
    # the body faces -y).
    rest = dict(zip(adapter.keypoint_names, adapter.keypoints(adapter.default_params())[0]))
    assert rest["head_top"][2] > rest["head"][2] > rest["left_knee"][2] > rest["left_toe"][2]
    # Anny places the pelvis, the hips and the spine elsewhere than the other models.
    assert not {"pelvis", "left_hip", "spine1"} & set(adapter.keypoint_names)
    centre, front, up = adapter.view_frame(adapter.keypoints(adapter.default_params())[0])
    assert up[2] > 0.5 and front[1] < 0 and abs(front[2]) < 0.2 * np.linalg.norm(front)
    assert rest["nose"][1] < rest["head"][1] and rest["left_toe"][1] < rest["left_heel"][1]
    assert rest["left_heel"][2] < rest["left_ankle"][2]


def test_converts_a_body_to_and_from_real_smplx(body):
    from tests.conftest import real_model_dir_or_skip

    root = real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    rng = np.random.default_rng(0)
    params = {"body_pose": rng.normal(size=(1, 63)) * 0.1, "betas": rng.normal(size=(1, 10))}
    there = convert(
        params, src="smplx", dst=body, model_dir=root, backend="torch", fit_surface=False
    )
    assert there.errors.mean() < 0.03
    assert there.params["body_pose"].shape == (1, 309)
    # The model is neutral: the gender stays as it was, like the age.
    assert np.all(there.params["phenotype"][:, [0, 1, 8, 9, 10]] == 0.5)
    assert np.abs(there.params["body_pose"]).max() <= np.pi + 1e-9


def test_converting_a_body_to_smplx_keeps_its_shape(body):
    """Anny has its root and its hip joints elsewhere than SMPL-X: fitted to them, the
    body came out distorted (half of its volume outside the source)."""
    from tests.conftest import real_model_dir_or_skip

    root = real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    result = convert({}, src=body, dst="smplx", model_dir=root, backend="torch")
    assert result.errors.max() < 0.03
    measured = result.evaluate()
    assert measured.volume_iou.min() > 0.75
    assert np.all(np.abs(measured.volume_target / measured.volume_source - 1) < 0.1)
    # The neck and the head are not turned against each other (it was -1.45 and 1.62 rad
    # about the neck, before the twist of the body joints had a prior).
    pose = result.params["body_pose"].reshape(-1, 3)
    names = result.model.joint_names
    assert (
        np.linalg.norm(pose[[names.index("neck") - 1, names.index("head") - 1]], axis=1).max() < 0.8
    )


def test_the_official_method_is_offered_from_the_smpl_family_only():
    from hand2hand.conversion import conversion_methods

    assert conversion_methods("anny", "body") == ("fit", "anny")
    for source in ("smpl", "smplh", "smplx"):
        assert conversion_methods("anny", "body", src=source) == ("fit", "anny")
    assert conversion_methods("anny", "body", src="mhr") == ("fit",)
    assert conversion_methods("smplx", "body", src="anny") == ("fit",)
    assert conversion_methods("anny", "hand", src="mano") == ("fit",)


def test_converts_real_smplx_with_the_official_method(body):
    """``anny.AnnyInverter`` on Anny with the vertices of SMPL-X; the result is for Anny in
    its own topology."""
    from anny.paths import get_anny_cache_path

    from tests.conftest import real_model_dir_or_skip

    root = real_model_dir_or_skip("smplx/SMPLX_MALE.npz")
    if not (get_anny_cache_path() / "noncommercial" / "anny2smplx.pth").is_file():
        pytest.skip("The SMPL-X topology of Anny is not downloaded (non-commercial data)")
    rng = np.random.default_rng(0)
    params = {
        "body_pose": rng.normal(size=(2, 63)) * 0.1,
        "betas": np.repeat(rng.normal(size=(1, 10)), 2, axis=0),
        "global_orient": np.array([[0.3, 0.5, 0.1], [0.0, 0.0, 0.0]]),
        "transl": np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]]),
    }
    source = hand2hand.load_model("smplx", model_dir=root, gender="male")
    result = convert(params, src=source, dst="anny", method="anny", model_dir=root)
    assert result.part == "body" and result.model.num_vertices == body.num_vertices
    found = result.params["phenotype"]
    labels = body.phenotype_labels
    # The gender of the source and the age of an adult are not fitted; the build is.
    assert np.all(found[:, labels.index("gender")] == 0.0)
    np.testing.assert_allclose(found[:, labels.index("age")], 0.8, atol=1e-6)
    assert np.all(found[:, [labels.index(n) for n in ("african", "asian", "caucasian")]] == 0.5)
    assert np.ptp(found, axis=0).max() < 0.05  # one person in both frames
    # The surfaces agree (the joints of the two models are not at the same places).
    measured = result.evaluate()
    assert measured.surface_distance.max() < 0.008
    assert measured.volume_iou.min() > 0.8
    assert np.abs(result.params["body_pose"]).max() < 1.5  # a plain pose stays plain
