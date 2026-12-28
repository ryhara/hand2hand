"""The conversion adapters and the models agree.

The adapters evaluate the models with their own code (only what a fit needs), so these
tests guard against the two drifting apart: every argument of a model's ``forward`` is
understood by its adapter, and gives the same surface.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hand2hand.conversion import convert, get_adapter
from hand2hand.geometry import POSE_FORMATS, matrix_to_rot6d
from hand2hand.models.gnm import GNM
from hand2hand.models.mano import MANO
from hand2hand.models.nimble import NIMBLE
from hand2hand.models.piano import PIANO
from hand2hand.models.smpl import JOINT_NAMES as SMPL_JOINTS
from hand2hand.models.smpl import SMPL
from hand2hand.models.smplx import JOINT_NAMES as SMPLX_JOINTS
from hand2hand.models.smplx import SMPLX
from hand2hand.models.uhm import UHM
from hand2hand.models.umetrack import UmeTrack
from tests.conftest import real_model_dir_or_skip
from tests.conversion.test_body import make_dummy_body_dict
from tests.conversion.test_convert import make_dummy_mhr_hand_rig
from tests.models.test_gnm import make_dummy_gnm
from tests.models.test_mano import make_dummy_mano_dict
from tests.models.test_nimble import make_dummy_nimble_dict
from tests.models.test_piano import make_dummy_piano_dict
from tests.models.test_uhm import make_dummy_uhm
from tests.models.test_umetrack import make_dummy_umetrack_dict


def _adapters():
    return {
        "mano": get_adapter(MANO.from_dict(make_dummy_mano_dict())),
        "umetrack": get_adapter(UmeTrack.from_dict(make_dummy_umetrack_dict())),
        "mhr": get_adapter(make_dummy_mhr_hand_rig()),
        "nimble": get_adapter(NIMBLE.from_dict(make_dummy_nimble_dict())),
        "piano": get_adapter(PIANO.from_dict(make_dummy_piano_dict())),
        "uhm": get_adapter(UHM.from_dict(*make_dummy_uhm())),
        "gnm": get_adapter(GNM.from_arrays(make_dummy_gnm())),
        "gnm-body": get_adapter(GNM.from_arrays(make_dummy_gnm(), part="body"), part="body"),
        "smpl": get_adapter(SMPL.from_dict(make_dummy_body_dict(SMPL_JOINTS, seed=1)), part="body"),
        "smplx": get_adapter(
            SMPLX.from_dict(make_dummy_body_dict(SMPLX_JOINTS, seed=2)), part="body"
        ),
    }


ALL = (
    "mano", "umetrack", "mhr", "nimble", "piano", "uhm", "gnm", "gnm-body", "smpl", "smplx",
)  # fmt: skip

# Every pose format of the models other than axis-angle: a new one must be added to
# ``_rotations`` below and to ``conversion.base.rotations_to_axis_angle``.
ROTATION_FORMATS = tuple(f for f in POSE_FORMATS if f != "axis_angle")


def _rotations(rng, joints, pose_format):
    matrices = Rotation.from_rotvec(rng.normal(size=(joints, 3)) * 0.3).as_matrix()
    return {"matrix": matrices, "rot6d": matrix_to_rot6d(matrices)}[pose_format]


@pytest.mark.parametrize("name", ALL)
def test_adapter_takes_every_argument_of_forward(name):
    adapter = _adapters()[name]
    forward = inspect.signature(adapter.model.forward).parameters
    taken = inspect.signature(adapter.from_model_params).parameters
    if any(p.kind == p.VAR_KEYWORD for p in taken.values()):
        # Arguments are checked by name inside: the defaults of forward must be accepted.
        defaults = {
            k: p.default for k, p in forward.items() if p.default is not inspect.Parameter.empty
        }
        adapter.from_model_params(**defaults)
    else:
        assert set(forward) - {"self"} <= set(taken)


@pytest.mark.parametrize(
    "name", ["mano", "umetrack", "mhr", "nimble", "gnm", "gnm-body", "smpl", "smplx"]
)
def test_converted_parameters_give_the_fitted_surface(name):
    """``model(**to_model_params(x))`` is the surface that the fit works with."""
    adapter = _adapters()[name]
    rng = np.random.default_rng(0)
    x = adapter.default_params()
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(1, g.size)) * 0.2
    out = adapter.model(**adapter.to_model_params(x))
    surface = adapter.surface_vertices(x)
    if surface.shape == out.vertices.shape:
        np.testing.assert_allclose(surface, out.vertices, atol=1e-10)


def test_smpl_family_options_match_the_model():
    adapter = _adapters()["smplx"]
    model = adapter.model
    rng = np.random.default_rng(1)

    # More betas and expression coefficients than are fitted; PCA hands on the mean pose.
    params = {
        "betas": rng.normal(size=16),
        "expression": rng.normal(size=20),
        "body_pose": rng.normal(size=63) * 0.2,
        "left_hand_pose": rng.normal(size=6),
        "use_pca": True,
    }
    # Options that only add joints to the output are ignored by the adapter.
    x = adapter.from_model_params(**params, extra_joints=True, face_landmarks=True)
    out = model(**params)
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-10)
    np.testing.assert_allclose(adapter.keypoints(x)[:, :22], out.joints[:, :22], atol=1e-10)
    back = adapter.to_model_params(x)
    assert back["betas"].shape == (1, 16)
    np.testing.assert_allclose(model(**back).vertices, out.vertices, atol=1e-10)

    # Poses as rotations, in every format that the models take.
    for pose_format in ROTATION_FORMATS:
        params = {
            "body_pose": _rotations(rng, 21, pose_format),
            "right_hand_pose": _rotations(rng, 15, pose_format),
            "global_orient": _rotations(rng, 1, pose_format)[0],
            "pose_format": pose_format,
        }
        x = adapter.from_model_params(**params)
        np.testing.assert_allclose(adapter.surface_vertices(x), model(**params).vertices, atol=1e-9)

    # The kid template.
    model = SMPL.from_dict(make_dummy_body_dict(SMPL_JOINTS, seed=1))
    model.set_kid_template(np.asarray(model.v_template) * 0.7)
    adapter = get_adapter(model, part="body")
    params = {"betas": rng.normal(size=10), "body_pose": rng.normal(size=69) * 0.2, "kid": 0.6}
    x = adapter.from_model_params(**params)
    out = model(**params)
    np.testing.assert_allclose(adapter.surface_vertices(x), out.vertices, atol=1e-10)
    np.testing.assert_allclose(adapter.keypoints(x)[:, :22], out.joints[:, :22], atol=1e-10)
    np.testing.assert_allclose(
        model(**adapter.to_model_params(x)).vertices, out.vertices, atol=1e-10
    )
    with pytest.raises(ValueError, match="kid template"):
        _adapters()["smpl"].from_model_params(kid=0.5)


def test_mano_options_match_the_model():
    adapter = _adapters()["mano"]
    rng = np.random.default_rng(2)
    for pose_format in ROTATION_FORMATS:
        params = {
            "hand_pose": _rotations(rng, 15, pose_format),
            "global_orient": _rotations(rng, 1, pose_format)[0],
            "pose_format": pose_format,
            "fingertips": True,
        }
        x = adapter.from_model_params(**params)
        np.testing.assert_allclose(
            adapter.surface_vertices(x), adapter.model(**params).vertices, atol=1e-10
        )
    with pytest.raises(ValueError, match="use_pca"):
        adapter.from_model_params(hand_pose=np.zeros(6), use_pca=True, pose_format="matrix")


def test_torch_models_and_tensors_are_accepted():
    torch = pytest.importorskip("torch")
    mano = MANO.from_dict(make_dummy_mano_dict())
    twin = mano.to("torch")  # single precision
    mhr = make_dummy_mhr_hand_rig()
    pose = np.full(45, 0.1)

    # A torch source with tensor arguments gives the same result as NumPy.
    reference = convert({"hand_pose": pose}, src=mano, dst=mhr, fit_shape=False)
    result = convert({"hand_pose": torch.tensor(pose)}, src=twin, dst=mhr, fit_shape=False)
    assert result.source_model is twin and isinstance(result.keypoints, np.ndarray)
    np.testing.assert_allclose(result.source_keypoints, reference.source_keypoints, atol=1e-5)
    assert abs(result.errors.mean() - reference.errors.mean()) < 1e-3
    assert np.isfinite(result.evaluate(voxel=0.01).mpjpe).all()

    # A torch target: the fit runs in torch, and the parameters are tensors that the given
    # model takes as they are.
    back = convert(result.params, src=mhr, dst=twin, fit_shape=False)
    assert back.model is twin
    assert all(torch.is_tensor(back.params[k]) for k in ("hand_pose", "betas", "transl"))
    assert back.params["hand_pose"].dtype == torch.float32
    out = twin(**back.params, fingertips=True)
    assert torch.is_tensor(out.vertices)
    names = twin.output_joint_names(fingertips=True)
    index = [names.index(n) for n in back.keypoint_names]
    np.testing.assert_allclose(out.joints[:, index].numpy(), back.keypoints, atol=1e-5)


@pytest.mark.parametrize("name", ALL)
def test_torch_copy_of_an_adapter_matches_numpy(name):
    """What a torch fit evaluates is what the NumPy adapter computes, and differentiable."""
    torch = pytest.importorskip("torch")
    adapter = _adapters()[name]
    twin = adapter.to("torch")
    rng = np.random.default_rng(3)
    x = adapter.default_params()
    for g in adapter.groups:
        x[g.name] = rng.normal(size=(2, g.size)) * 0.2
    x = {k: np.repeat(v, 2, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}
    tensors = {k: twin.asarray(v).requires_grad_(True) for k, v in x.items()}

    keypoints = twin.keypoints(tensors)
    assert torch.is_tensor(keypoints) and keypoints.dtype == torch.float64
    np.testing.assert_allclose(keypoints.detach().numpy(), adapter.keypoints(x), atol=1e-12)
    surface = keypoints  # a model of the bones has no surface
    if adapter.has_surface:
        some = np.arange(0, adapter.surface_vertices(x).shape[1], 3)
        for index in (None, some):
            surface = twin.surface_vertices(tensors, index)
            np.testing.assert_allclose(
                surface.detach().numpy(), adapter.surface_vertices(x, index), atol=1e-12
            )
    surface.sum().backward()
    gradients = [tensors[g.name].grad for g in adapter.groups]
    assert all(torch.isfinite(g).all() for g in gradients)
    assert sum(bool(g.abs().sum() > 0) for g in gradients) >= len(gradients) - 1


def test_fit_in_torch_matches_numpy():
    pytest.importorskip("torch")
    mano = MANO.from_dict(make_dummy_mano_dict())
    mhr = make_dummy_mhr_hand_rig()
    rng = np.random.default_rng(4)
    params = {
        "hand_pose": rng.normal(size=(5, 45)) * 0.2,
        "betas": np.tile(rng.normal(size=10), (5, 1)),
    }
    # The two solvers take different paths: on these random models they can end in
    # different local minima, so the errors are compared loosely.
    reference = convert(params, src=mano, dst=mhr, backend="numpy")
    result = convert(params, src=mano, dst=mhr, backend="torch")
    assert isinstance(result.params["model_parameters"], np.ndarray)  # as the model given
    assert result.errors.shape == reference.errors.shape
    assert result.errors.mean() < reference.errors.mean() * 1.25 + 1e-5
    back = convert(reference.params, src=mhr, dst=mano, backend="numpy")
    again = convert(reference.params, src=mhr, dst=mano, backend="torch")
    assert again.errors.mean() < back.errors.mean() * 1.25 + 1e-5
    with pytest.raises(ValueError, match="backend"):
        convert(params, src=mano, dst=mhr, backend="jax")


def test_batched_solver_matches_scipy():
    torch = pytest.importorskip("torch")
    from scipy.optimize import least_squares

    from hand2hand.conversion.fit import levenberg_marquardt

    rng = np.random.default_rng(5)
    matrix = torch.tensor(rng.normal(size=(4, 9, 3)))
    data = torch.tensor(rng.normal(size=(4, 9)))

    def residuals(x, which=slice(None)):  # (F, M, 3) -> (F, M, 9): a curve fit per problem
        a, b = matrix[which][:, None], data[which][:, None]
        return (
            torch.einsum("fmkn,fmn->fmk", a.expand(-1, x.shape[1], -1, -1), torch.sin(x))
            + x[..., :1] ** 2
            - b
        )

    start = torch.zeros(4, 3, dtype=torch.float64)
    solution = levenberg_marquardt(residuals, start).numpy()
    for f in range(4):
        expected = least_squares(
            lambda v, f=f: residuals(torch.tensor(v)[None, None], [f])[0, 0].numpy(), np.zeros(3)
        )
        cost = 0.5 * (residuals(torch.tensor(solution[f])[None, None], [f]) ** 2).sum().item()
        assert cost <= expected.cost * (1 + 1e-6) + 1e-12

    # A looser tolerance on the change of the cost ends the problems earlier.
    calls = []

    def counted(x, which=slice(None)):
        calls.append(x.shape[1])
        return residuals(x, which)

    levenberg_marquardt(counted, start)
    exact = len(calls)
    early = levenberg_marquardt(counted, start, cost_tolerance=1e-2).numpy()
    assert len(calls) - exact < exact
    for f in range(4):
        cost = 0.5 * (residuals(torch.tensor(early[f])[None, None], [f]) ** 2).sum().item()
        before = 0.5 * (residuals(start[f][None, None], [f]) ** 2).sum().item()
        assert cost < before


def test_real_surface_fits_in_torch_match_numpy():
    """Closest-point and vertex-to-vertex fits, with MHR's pose correctives."""
    pytest.importorskip("torch")
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    params = {"betas": [2.0], "hand_pose": [0.5, -0.5], "use_pca": True}
    options = {"src": "mano", "dst": "mhr", "fit_surface": True, "model_dir": root}
    reference = convert(params, backend="numpy", **options)
    result = convert(params, backend="torch", **options)
    assert result.surface_error[0] < reference.surface_error[0] * 1.1 + 1e-4
    assert result.errors.mean() < reference.errors.mean() * 1.1 + 1e-4
    back = convert(reference.params, src="mhr", dst="mano", backend="torch", model_dir=root)
    assert back.errors.mean() < 2e-3
