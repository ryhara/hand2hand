"""SOMA-X hand and body: the wrapper around the official ``soma`` package.

There is no dummy model: the forward pass is that of ``soma``. The tests run when the
package is installed (``hand2hand[soma]``) and its assets are already on this machine, in
the model directory or in the Hugging Face cache; they never download anything.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

torch = pytest.importorskip("torch")
soma = pytest.importorskip("soma")

from hand2hand.conversion import (  # noqa: E402
    conversion_methods,
    convert,
    convertible_models,
    get_adapter,
)
from hand2hand.models import soma as soma_module  # noqa: E402
from hand2hand.models.soma import (  # noqa: E402
    NUM_BETAS,
    NUM_BODY_BETAS,
    NUM_BODY_JOINTS,
    NUM_BODY_POSE,
    NUM_HAND_POSE,
    NUM_JOINTS,
    SOMA,
    SOMABody,
    SOMAHand,
)
from hand2hand.paths import ENV_MODEL_DIR  # noqa: E402


def _local_assets() -> Path | None:
    for root in (os.environ.get(ENV_MODEL_DIR), "models"):
        if root:
            for rel in ("", *soma_module.ASSET_DIRS):
                if (Path(root) / rel / soma_module.ASSET_FILE).is_file():
                    return Path(root) / rel
    from huggingface_hub import snapshot_download

    revision = inspect.signature(soma.get_assets_dir).parameters["revision"].default
    try:
        return Path(
            snapshot_download(
                soma.assets.REPO_ID, repo_type="model", revision=revision, local_files_only=True
            )
        )
    except Exception:
        return None


@pytest.fixture(scope="module")
def model() -> SOMA:
    assets = _local_assets()
    if assets is None:
        pytest.skip("The SOMA-X assets are not on this machine")
    return SOMA(side="right", model_dir=assets)


def random_params(batch: int = 3, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "betas": rng.normal(size=(batch, NUM_BETAS)),
        "hand_pose": rng.normal(size=(batch, NUM_HAND_POSE)) * 0.2,
        "global_orient": rng.normal(size=(batch, 3)) * 0.5,
        "transl": rng.normal(size=(batch, 3)),
    }


def test_output_is_a_hand_in_metres_with_the_wrist_at_transl(model):
    out = model()
    assert out.vertices.shape == (1, model.num_vertices, 3)
    assert out.joints.shape == (1, NUM_JOINTS, 3)
    assert out.vertices.dtype == np.float64
    np.testing.assert_allclose(out.joints[0, 0], 0.0, atol=1e-12)
    length = np.linalg.norm(out.joints[0, model.joint_names.index("middle_tip")])
    assert 0.12 < length < 0.25
    params = random_params()
    np.testing.assert_allclose(model(**params).joints[:, 0], params["transl"], atol=1e-9)


def test_global_orient_turns_the_hand_about_the_wrist_in_the_wrist_frame(model):
    rest = model().joints[0]
    vector = np.array([0.3, -0.2, 0.5])
    frame = model.wrist_frame
    rotation = frame.T @ Rotation.from_rotvec(vector).as_matrix() @ frame
    np.testing.assert_allclose(model(global_orient=vector).joints[0], rest @ rotation.T, atol=1e-6)


def test_identities_are_prepared_once_without_changing_the_result(model):
    params = random_params(batch=5)
    params["betas"][3] = params["betas"][0]
    params["betas"][4] = params["betas"][1]
    params["bone_scales"] = 1.0 + np.random.default_rng(1).normal(size=(5, 24)) * 0.05
    whole = model(**params)
    for i in (4, 0, 2):  # also after the layer has been prepared for other identities
        one = model(**{k: v[i : i + 1] for k, v in params.items()})
        np.testing.assert_allclose(whole.vertices[i], one.vertices[0], atol=1e-12)
        np.testing.assert_allclose(whole.joints[i], one.joints[0], atol=1e-12)
    again = model(**params)
    np.testing.assert_array_equal(again.vertices, whole.vertices)


def test_matches_the_official_layer(model):
    params = random_params()
    layer = soma.SOMAHandLayer(
        data_root=_local_assets(), hand_type="right", device="cpu", mode="torch",
        correctives_model_path=None,
    )  # fmt: skip
    layer = layer.double().requires_grad_(False)
    poses = np.concatenate((params["global_orient"], params["hand_pose"]), axis=1)
    with torch.no_grad():
        expected = layer(
            torch.tensor(poses).reshape(-1, NUM_JOINTS, 3),
            torch.tensor(params["betas"]),
            global_translation=torch.tensor(params["transl"]),
        )
    out = model(**params)
    np.testing.assert_allclose(out.vertices, expected["vertices"].numpy(), atol=1e-12)
    np.testing.assert_allclose(out.joints, expected["joints"].numpy(), atol=1e-12)


def test_torch_model_matches_numpy_and_has_gradients(model):
    params = random_params()
    expected = model(**params)
    twin = model.to("torch", dtype=torch.float64)
    assert (model.backend, twin.backend) == ("numpy", "torch")
    tensors = {k: torch.tensor(v, requires_grad=True) for k, v in params.items()}
    out = twin(**tensors)
    np.testing.assert_allclose(out.vertices.detach().numpy(), expected.vertices, atol=1e-12)
    out.vertices.square().sum().backward()
    for name, value in tensors.items():
        assert torch.isfinite(value.grad).all() and value.grad.abs().sum() > 0, name
    single = model.to("torch")(**params)
    assert single.vertices.dtype == torch.float32
    np.testing.assert_allclose(single.vertices.numpy(), expected.vertices, atol=1e-4)


def test_left_hand_mirrors_the_right(model):
    left = SOMA(side="left", model_dir=_local_assets())
    # The two hands are reflections of each other through the wrist.
    np.testing.assert_allclose(left().joints[0], -model().joints[0], atol=1e-4)
    assert left.side == "left" and left().vertices.shape == model().vertices.shape


def test_adapter_agrees_with_the_model(model):
    adapter = get_adapter(model)
    forward = set(inspect.signature(model.forward).parameters) - {"self"}
    assert forward <= set(inspect.signature(adapter.from_model_params).parameters)
    with pytest.raises(TypeError):
        model(body_pose=np.zeros(3))
    rng = np.random.default_rng(0)
    x = adapter.default_params(2)
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(2, g.size)) * 0.2
    out = model(**adapter.to_model_params(x))
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-12)
    rotation = Rotation.random(2, random_state=1).as_matrix()
    translation = rng.normal(size=(2, 3))
    before = adapter.keypoints(x)
    after = adapter.keypoints(adapter.apply_rigid(x, rotation, translation))
    expected = np.einsum("bij,bkj->bki", rotation, before) + translation[:, None]
    np.testing.assert_allclose(after, expected, atol=1e-9)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_converting_soma_to_itself_recovers_the_keypoints(model, backend):
    assert "soma" in convertible_models("hand")
    params = random_params(batch=2, seed=3)
    params["betas"][1] = params["betas"][0]
    result = convert(params, src=model, dst=model, backend=backend)
    assert result.errors.max() < 2e-3  # the priors keep it from being exact
    assert result.params["betas"].shape == (2, NUM_BETAS)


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
    # The shape is matched on the surface: the hand keeps its volume and its thickness.
    measured = there.evaluate()
    assert np.all(np.abs(measured.volume_target / measured.volume_source - 1) < 0.08)
    assert np.abs(measured.thickness_bias).max() < 0.4e-3
    back = convert(there.params, src=model, dst="mano", model_dir=root, backend="torch")
    assert back.errors.mean() < 0.004


# --- body ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def body() -> SOMA:
    assets = _local_assets()
    if assets is None:
        pytest.skip("The SOMA-X assets are not on this machine")
    return SOMA(part="body", model_dir=assets)


def random_body_params(batch: int = 2, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "betas": rng.normal(size=(batch, NUM_BODY_BETAS)),
        "body_pose": rng.normal(size=(batch, NUM_BODY_POSE)) * 0.1,
        "global_orient": rng.normal(size=(batch, 3)) * 0.5,
        "transl": rng.normal(size=(batch, 3)),
    }


def test_soma_is_a_hand_or_a_body(model, body):
    assert isinstance(model, SOMAHand) and isinstance(body, SOMABody)
    assert isinstance(model, SOMA) and isinstance(body, SOMA)
    assert (model.part, body.part) == ("hand", "body")
    with pytest.raises(ValueError):
        SOMA(part="face")
    with pytest.raises(ValueError):
        SOMA(side="right", identity="smplx")


def test_body_matches_the_official_layer(body):
    params = random_body_params()
    params["bone_scales"] = 1.0 + np.random.default_rng(1).normal(size=(2, 60)) * 0.05
    layer = soma.SOMALayer(
        data_root=_local_assets(), device="cpu", identity_model_type="soma", mode="torch",
        correctives_model_path=None,
    )  # fmt: skip
    layer = layer.double().requires_grad_(False)
    poses = np.concatenate((params["global_orient"], params["body_pose"]), axis=1)
    with torch.no_grad():
        expected = layer(
            torch.tensor(poses).reshape(-1, NUM_BODY_JOINTS, 3),
            torch.tensor(params["betas"]),
            transl=torch.tensor(params["transl"]),
            scale_params=torch.tensor(params["bone_scales"]),
            apply_correctives=False,
        )
    out = body(**params)
    assert out.vertices.shape == (2, body.num_vertices, 3)
    assert out.joints.shape == (2, NUM_BODY_JOINTS, 3)
    assert len(body.joint_names) == NUM_BODY_JOINTS and body.joint_names[0] == "Hips"
    # The vertices are blended by our own code (see SOMABody._pose).
    np.testing.assert_allclose(out.vertices, expected["vertices"].numpy(), atol=1e-10)
    np.testing.assert_allclose(out.joints, expected["joints"].numpy(), atol=1e-12)
    np.testing.assert_allclose(out.joints[:, 0], params["transl"], atol=1e-9)


def test_body_evaluates_chosen_vertices_and_copies(body):
    params = random_body_params()
    whole = body(**params)
    index = np.arange(0, body.num_vertices, 37)
    pose = params.pop("body_pose")
    joints, vertices = body.evaluate(params["betas"], pose, params["global_orient"],
                                     params["transl"], index=index)  # fmt: skip
    np.testing.assert_allclose(vertices, whole.vertices[:, index], atol=1e-12)
    np.testing.assert_allclose(joints, whole.joints, atol=1e-12)
    twin = body.to("torch", dtype=torch.float64)
    out = twin(betas=torch.tensor(params["betas"]), body_pose=torch.tensor(pose),
               global_orient=torch.tensor(params["global_orient"]),
               transl=torch.tensor(params["transl"]))  # fmt: skip
    np.testing.assert_allclose(out.vertices.numpy(), whole.vertices, atol=1e-12)


def test_body_adapter_agrees_with_the_model(body):
    adapter = get_adapter(body, part="body")
    assert adapter.has_fingers and "left_index1" in adapter.keypoint_names
    assert "soma" in convertible_models("body")
    rng = np.random.default_rng(0)
    x = adapter.default_params(2)
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(2, g.size)) * 0.1
    out = body(**adapter.to_model_params(x))
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-12)
    rotation = Rotation.random(2, random_state=1).as_matrix()
    translation = rng.normal(size=(2, 3))
    before = adapter.keypoints(x)
    after = adapter.keypoints(adapter.apply_rigid(x, rotation, translation))
    expected = np.einsum("bij,bkj->bki", rotation, before) + translation[:, None]
    np.testing.assert_allclose(after, expected, atol=1e-9)
    # The points on the surface are where their names say, in the rest pose (y is up).
    rest = dict(zip(adapter.keypoint_names, adapter.keypoints(adapter.default_params())[0]))
    assert rest["head_top"][1] > rest["head"][1] > rest["pelvis"][1] > rest["left_toe"][1]
    assert rest["nose"][2] > rest["head"][2] and rest["left_toe"][2] > rest["left_heel"][2]


# --- the official conversion (method="soma") ------------------------------------------------


def test_methods_are_listed_and_checked():
    assert conversion_methods("soma") == ("fit", "soma", "soma-analytic")
    assert conversion_methods("soma", "body") == ("fit", "soma", "soma-analytic")
    assert conversion_methods("mano") == ("fit",)
    assert conversion_methods("soma", src="mano") == ("fit", "soma", "soma-analytic")
    assert conversion_methods("soma", src="umetrack") == ("fit",)
    assert conversion_methods("soma", "body", src="smplx") == ("fit", "soma", "soma-analytic")
    assert conversion_methods("soma", "body", src="mhr") == ("fit",)
    # To MANO the methods belong to the source (SOMA); nothing else converts to MANO so.
    assert conversion_methods("mano", src="soma") == ("fit", "soma", "soma-analytic")
    assert conversion_methods("mano", src="umetrack") == ("fit",)
    assert conversion_methods("smplx", "body", src="soma") == ("fit",)
    with pytest.raises(ValueError, match="method must be one of"):
        convert(None, src="mano", dst="mano", method="soma")


def test_official_method_is_for_the_models_that_soma_takes_its_identity_from(model):
    from hand2hand.models.umetrack import UmeTrack
    from tests.models.test_umetrack import make_dummy_umetrack_dict

    source = UmeTrack.from_dict(make_dummy_umetrack_dict())
    with pytest.raises(ValueError, match="method must be one of"):
        convert(None, src=source, dst="soma", method="soma")
    with pytest.raises(ValueError, match="give dst by name"):
        convert(None, src=source, dst=model, method="soma")


@pytest.mark.parametrize("method", ["soma", "soma-analytic"])
def test_official_method_converts_mano_in_the_same_form(model, method):
    from tests.conftest import real_model_dir_or_skip

    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    rng = np.random.default_rng(0)
    params = {
        "hand_pose": rng.normal(size=(3, 45)) * 0.2,
        "betas": np.concatenate((np.tile(rng.normal(size=(1, 10)), (2, 1)), np.zeros((1, 10)))),
        "global_orient": rng.normal(size=(3, 3)) * 0.5,
        "transl": rng.normal(size=(3, 3)) * 0.1,
        "flat_hand_mean": True,
    }
    result = convert(params, src="mano", dst="soma", model_dir=root, method=method)
    # SOMA with the identity of MANO: the betas are those of the source.
    assert result.model.identity == "mano" and result.part == "hand"
    np.testing.assert_allclose(result.params["betas"], params["betas"])
    assert result.params["hand_pose"].shape == (3, NUM_HAND_POSE)
    assert result.errors.shape == (3, 21) and result.errors.mean() < 0.012
    # The surfaces agree: every MANO vertex is close to the SOMA mesh.
    from scipy.spatial import cKDTree

    from hand2hand.models.mano import MANO

    source = MANO(side="right", model_dir=root)(**params).vertices
    out = result.model(**result.params).vertices
    distance = np.mean([cKDTree(out[b]).query(source[b])[0].mean() for b in range(3)])
    assert distance < 0.003
    assert np.isfinite(result.evaluate().summary()["mpjpe"])


def test_official_method_converts_a_body(body):
    from tests.conftest import real_model_dir_or_skip

    root = real_model_dir_or_skip("smplx/SMPLX_NEUTRAL.npz")
    rng = np.random.default_rng(0)
    params = {"body_pose": rng.normal(size=(1, 63)) * 0.15, "betas": rng.normal(size=(1, 10))}
    result = convert(params, src="smplx", dst="soma", model_dir=root, method="soma-analytic")
    assert result.model.identity == "smplx" and result.part == "body"
    assert result.params["body_pose"].shape == (1, NUM_BODY_POSE)
    from scipy.spatial import cKDTree

    from hand2hand.models.smplx import SMPLX

    source = SMPLX(gender="neutral", model_dir=root)(**params).vertices[0]
    out = result.model(**result.params).vertices[0]
    assert cKDTree(out).query(source)[0].mean() < 0.008


def test_official_method_converts_back_to_mano(model):
    from hand2hand.models.mano import MANO
    from tests.conftest import real_model_dir_or_skip

    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    rng = np.random.default_rng(0)
    params = {
        "hand_pose": rng.normal(size=(3, 45)) * 0.25,
        "betas": np.tile(rng.normal(size=(1, 10)), (3, 1)),
        "global_orient": rng.normal(size=(3, 3)) * 0.5,
        "transl": rng.normal(size=(3, 3)) * 0.1,
        "flat_hand_mean": True,
    }
    mano = MANO(side="right", model_dir=root)
    original = mano(**params).vertices
    # With the identity of MANO the betas are taken over, and the round trip is close.
    there = convert(params, src="mano", dst="soma", model_dir=root, method="soma")
    back = convert(there.params, src=there.model, dst="mano", model_dir=root, method="soma")
    assert isinstance(back.model, MANO) and back.params["hand_pose"].shape == (3, 45)
    np.testing.assert_allclose(back.params["betas"], params["betas"])
    assert np.linalg.norm(back.model(**back.params).vertices - original, axis=-1).mean() < 2e-3
    # A SOMA hand with its own identity: the betas of MANO are fitted to its rest shape.
    own = {"betas": rng.normal(size=(2, 20)) * 0.5, "hand_pose": rng.normal(size=(2, 72)) * 0.2}
    own["betas"][1] = own["betas"][0]
    result = convert(own, src=model, dst="mano", model_dir=root, method="soma-analytic")
    np.testing.assert_allclose(result.params["betas"][0], result.params["betas"][1])
    assert result.evaluate().summary()["surface_distance"] < 4e-3
