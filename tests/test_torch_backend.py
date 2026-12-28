"""The torch backend: same values as NumPy, and usable gradients (needs PyTorch)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix, matrix_to_rot6d, nearest_rotation
from hand2hand.models.dart import DART
from hand2hand.models.farm import FARMArm, FARMLimb
from hand2hand.models.gnm import GNM
from hand2hand.models.html import HTML
from hand2hand.models.mano import MANO
from hand2hand.models.mhr import MHR
from hand2hand.models.nimble import NIMBLE
from hand2hand.models.piano import PIANO
from hand2hand.models.smpl import SMPL
from hand2hand.models.smplh import SMPLH
from hand2hand.models.smplx import SMPLX
from hand2hand.models.uhm import UHM
from hand2hand.models.umetrack import UmeTrack
from tests.models.test_dart import make_dummy_dart_mesh
from tests.models.test_farm import make_dummy_farm_dict
from tests.models.test_gnm import make_dummy_gnm
from tests.models.test_html import make_dummy_uv
from tests.models.test_mano import make_dummy_mano_dict
from tests.models.test_mhr import make_dummy_mhr
from tests.models.test_nimble import make_dummy_nimble_dict
from tests.models.test_piano import make_dummy_piano_dict
from tests.models.test_smpl import make_dummy_smpl_dict
from tests.models.test_smplh import make_dummy_smplh_dict
from tests.models.test_smplx import make_dummy_smplx_arrays
from tests.models.test_uhm import make_dummy_uhm
from tests.models.test_umetrack import make_dummy_umetrack_dict

torch = pytest.importorskip("torch")

HAND = {"betas": 10, "hand_pose": 45, "global_orient": 3, "transl": 3}
BODY = {"betas": 10, "body_pose": 69, "global_orient": 3, "transl": 3}
BODY_HANDS = {**BODY, "body_pose": 63, "left_hand_pose": 45, "right_hand_pose": 45}
# name -> (model, sizes of the parameters)
MODELS = {
    "mano": lambda: (MANO.from_dict(make_dummy_mano_dict()), HAND),
    "dart": lambda: (
        DART.from_dict(make_dummy_mano_dict(), make_dummy_dart_mesh(make_dummy_mano_dict())),
        HAND,
    ),
    "html": lambda: (
        HTML.from_dict(make_dummy_mano_dict(), make_dummy_uv(make_dummy_mano_dict())),
        HAND,
    ),
    "smpl": lambda: (SMPL.from_dict(make_dummy_smpl_dict()), BODY),
    "smplh": lambda: (SMPLH.from_dict(make_dummy_smplh_dict()), BODY_HANDS),
    "smplx": lambda: (
        SMPLX.from_dict(make_dummy_smplx_arrays()),
        {**BODY_HANDS, "expression": 10, "jaw_pose": 3, "leye_pose": 3, "reye_pose": 3},
    ),
    "umetrack": lambda: (
        UmeTrack.from_dict(make_dummy_umetrack_dict()),
        {"joint_angles": 20, "global_orient": 3, "transl": 3},
    ),
    "nimble": lambda: (
        NIMBLE.from_dict(make_dummy_nimble_dict()),
        {"betas": 20, "hand_pose": 57, "global_orient": 3, "transl": 3},
    ),
    "piano": lambda: (
        PIANO.from_dict(make_dummy_piano_dict()),
        {"betas": 30, "hand_pose": 57, "global_orient": 3, "transl": 3},
    ),
    "uhm": lambda: (
        UHM.from_dict(*make_dummy_uhm()),
        {"id_code": 32, "hand_pose": 69, "global_orient": 3, "transl": 3},
    ),
    "farm": lambda: (
        FARMArm.from_dict(make_dummy_farm_dict()),
        {"arm_shape": 5, "global_orient": 3, "transl": 3},
    ),
    "farm-limb": lambda: (
        FARMLimb.from_dict(make_dummy_farm_dict(), make_dummy_mano_dict()),
        {**HAND, "arm_shape": 5, "wrist_pose": 3},
    ),
    "gnm": lambda: (
        GNM.from_arrays(make_dummy_gnm()),
        {"identity": 41, "hand_pose": 60, "global_orient": 3, "transl": 3},
    ),
    "gnm-body": lambda: (
        GNM.from_arrays(make_dummy_gnm(), part="body"),
        {"identity": 93, "expression": 51, "body_pose": 189, "global_orient": 3, "transl": 3},
    ),
    "mhr": lambda: (
        MHR.from_arrays(*make_dummy_mhr()),
        {"identity": 45, "model_parameters": 204, "expression": 72},
    ),
}


def random_params(sizes: dict, batch: int = 2, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    return {name: rng.normal(size=(batch, n)) * 0.3 for name, n in sizes.items()}


@pytest.mark.parametrize("name", MODELS)
def test_torch_matches_numpy(name):
    model, sizes = MODELS[name]()
    params = random_params(sizes)
    expected = model(**params)
    twin = model.to("torch", dtype=torch.float64)
    assert (model.backend, twin.backend) == ("numpy", "torch")
    out = twin(**{k: torch.tensor(v) for k, v in params.items()})
    assert isinstance(out.vertices, torch.Tensor)
    np.testing.assert_allclose(out.vertices.numpy(), expected.vertices, atol=1e-12)
    np.testing.assert_allclose(out.joints.numpy(), expected.joints, atol=1e-12)
    np.testing.assert_array_equal(out.faces, expected.faces)


@pytest.mark.parametrize("name", MODELS)
def test_float32_is_the_default_and_takes_numpy_input(name):
    model, sizes = MODELS[name]()
    params = random_params(sizes)
    out = model.to("torch")(**params)
    assert out.vertices.dtype == torch.float32
    np.testing.assert_allclose(out.vertices.numpy(), model(**params).vertices, atol=1e-4)


@pytest.mark.parametrize("name", MODELS)
def test_gradients_are_finite_at_the_zero_pose(name):
    model, sizes = MODELS[name]()
    twin = model.to("torch")
    params = {k: torch.zeros(1, n, requires_grad=True) for k, n in sizes.items()}
    out = twin(**params)
    (out.vertices.sum() + out.joints.sum()).backward()
    for key, value in params.items():
        assert value.grad is not None and torch.isfinite(value.grad).all(), key


@pytest.mark.parametrize("name", ["mano", "umetrack", "nimble", "piano", "uhm", "farm-limb", "gnm"])
def test_gradients_match_finite_differences(name):
    model, sizes = MODELS[name]()
    twin = model.to("torch", dtype=torch.float64)
    names = list(sizes)
    params = [
        torch.tensor(v[:1], requires_grad=True) for v in random_params(sizes, seed=1).values()
    ]

    def joints(*values):
        return twin(**dict(zip(names, values))).joints

    assert torch.autograd.gradcheck(joints, params, atol=1e-6)


def test_smplx_extra_joints_and_face_landmarks():
    model, sizes = MODELS["smplx"]()
    model.extra_joint_vertices = tuple(range(21))  # the real ones need the real mesh
    params = random_params(sizes)
    flags = {"extra_joints": True, "face_landmarks": True, "face_contour": True}
    expected = model(**params, **flags)
    twin = model.to("torch", dtype=torch.float64)
    tensors = {k: torch.tensor(v, requires_grad=True) for k, v in params.items()}
    out = twin(**tensors, **flags)
    assert out.joints.shape == (2, 55 + 21 + 51 + 17, 3)
    np.testing.assert_allclose(out.joints.detach().numpy(), expected.joints, atol=1e-12)
    out.joints.sum().backward()
    assert all(torch.isfinite(v.grad).all() for v in tensors.values())


def test_rotation_matrix_input():
    model, sizes = MODELS["mano"]()
    twin = model.to("torch", dtype=torch.float64)
    params = random_params(sizes)
    hand_pose = torch.tensor(params["hand_pose"]).reshape(2, 15, 3)
    rotations = axis_angle_to_matrix(hand_pose).requires_grad_()
    out = twin(betas=params["betas"], hand_pose=rotations, pose_format="matrix")
    expected = model(betas=params["betas"], hand_pose=params["hand_pose"], flat_hand_mean=True)
    np.testing.assert_allclose(out.vertices.detach().numpy(), expected.vertices, atol=1e-12)
    out.vertices.sum().backward()
    assert torch.isfinite(rotations.grad).all()


def test_rot6d_input_is_differentiable():
    model, sizes = MODELS["mano"]()
    twin = model.to("torch")
    # What a network would output: unconstrained values, here the identity plus noise.
    identity = matrix_to_rot6d(torch.eye(3)).repeat(2, 15, 1)
    rot6d = (identity + 0.1 * torch.randn(2, 15, 6)).requires_grad_()
    out = twin(hand_pose=rot6d, pose_format="rot6d")
    out.joints.sum().backward()
    assert torch.isfinite(rot6d.grad).all() and rot6d.grad.abs().max() > 0


def test_kid_template_follows_the_backend():
    data = make_dummy_smpl_dict()
    model = SMPL.from_dict(data, kid_template=data["v_template"] * 0.7)
    twin = model.to("torch", dtype=torch.float64)
    kid = torch.tensor([0.3, 0.9], dtype=torch.float64, requires_grad=True)
    out = twin(kid=kid)
    np.testing.assert_allclose(
        out.vertices.detach().numpy(), model(kid=[0.3, 0.9]).vertices, atol=1e-12
    )
    out.vertices.sum().backward()
    assert torch.isfinite(kid.grad).all()


def test_axis_angle_derivative_at_zero():
    aa = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    jac = torch.autograd.functional.jacobian(axis_angle_to_matrix, aa)  # (3, 3, 3)
    # d R / d aa_k at zero is the generator of the rotation about axis k.
    expected = np.zeros((3, 3, 3))
    for k, (i, j) in enumerate([(2, 1), (0, 2), (1, 0)]):
        expected[i, j, k], expected[j, i, k] = 1.0, -1.0
    np.testing.assert_allclose(jac.numpy(), expected, atol=1e-12)


def test_back_to_numpy():
    model, sizes = MODELS["mano"]()
    params = random_params(sizes)
    again = model.to("torch", dtype=torch.float64).to("numpy")
    assert again.backend == "numpy"
    np.testing.assert_allclose(again(**params).vertices, model(**params).vertices, atol=1e-12)


def test_importing_hand2hand_does_not_import_torch():
    code = "import sys, hand2hand; hand2hand.available_models(); print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_nearest_rotation():
    rng = np.random.default_rng(0)
    rotation = axis_angle_to_matrix(rng.normal(size=(6, 3)))
    # A rotation times a symmetric positive matrix, some of them nearly flat.
    axes = axis_angle_to_matrix(rng.normal(size=(6, 3)))
    stretch = np.einsum("bij,bj,bkj->bik", axes, 10.0 ** rng.uniform(-4, 0, size=(6, 3)), axes)
    matrix = rotation @ stretch
    np.testing.assert_allclose(nearest_rotation(matrix), rotation, atol=1e-9)
    tensor = torch.tensor(matrix, requires_grad=True)
    result = nearest_rotation(tensor)
    np.testing.assert_allclose(result.detach().numpy(), rotation, atol=1e-9)
    result[:, 0, 1].sum().backward()
    assert torch.isfinite(tensor.grad).all()
