"""The viewer's JavaScript implementation must match the Python one."""

from __future__ import annotations

import json
import pickle
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse

from hand2hand.models.dart import DART
from hand2hand.models.farm import FARM, FARMArm, FARMLimb
from hand2hand.models.gnm import GNM
from hand2hand.models.html import HTML
from hand2hand.models.mano import MANO
from hand2hand.models.mhr import MHR, NUM_EXPRESSION, NUM_IDENTITY, NUM_MODEL_PARAMS
from hand2hand.models.nimble import NIMBLE
from hand2hand.models.piano import PIANO
from hand2hand.models.smpl import SMPL
from hand2hand.models.smplh import SMPLH
from hand2hand.models.smplx import SMPLX
from hand2hand.models.uhm import UHM
from hand2hand.models.umetrack import UmeTrack
from tests.conftest import real_model_dir_or_skip
from tests.models.test_dart import make_dummy_dart_mesh, write_dummy_accessories, write_dummy_dart
from tests.models.test_farm import make_dummy_farm_dict, write_dummy_farm
from tests.models.test_gnm import make_dummy_gnm, random_gnm_params
from tests.models.test_html import make_dummy_texture as make_dummy_html_texture
from tests.models.test_html import make_dummy_uv as make_dummy_html_uv
from tests.models.test_mano import make_dummy_mano_dict
from tests.models.test_mhr import make_dummy_mhr
from tests.models.test_nimble import (
    TEX_SIDE,
    make_dummy_nimble_dict,
    make_dummy_texture,
    make_dummy_uv_lines,
)
from tests.models.test_piano import make_dummy_piano_dict
from tests.models.test_smpl import make_dummy_smpl_dict
from tests.models.test_smplh import make_dummy_smplh_dict
from tests.models.test_smplx import write_dummy_smplx
from tests.models.test_uhm import make_dummy_uhm, write_uhm_template
from tests.models.test_umetrack import make_dummy_umetrack_dict

NODE = shutil.which("node")
SCRIPT = Path(__file__).with_name("forward.mjs")

pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def run_viewer(adapter: str, variant: str, model_dir: Path, params: dict, tmp_path: Path) -> dict:
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(params))
    result = subprocess.run(
        [NODE, str(SCRIPT), adapter, variant, str(model_dir), str(params_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("flat_hand_mean", [False, True])
@pytest.mark.parametrize("protocol", [2, pickle.HIGHEST_PROTOCOL])
@pytest.mark.parametrize("pose_mode", ["pca", "full"])
def test_mano_viewer_matches_python(tmp_path, side, flat_hand_mean, protocol, pose_mode):
    data = make_dummy_mano_dict(n_verts=778)
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model_path = model_dir / f"MANO_{side.upper()}.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(data, f, protocol=protocol)

    betas = np.sin(np.arange(1, 11))
    orient = [0.3, -0.5, 0.8]
    params = {
        "betas": betas.tolist(),
        "globalOrient": orient,
        "flatHandMean": flat_hand_mean,
        "poseMode": pose_mode,
    }
    if pose_mode == "pca":
        # Components beyond numPca must be ignored.
        params["pca"] = np.cos(np.arange(1, 46)).tolist()
        params["numPca"] = 12
        pose = np.cos(np.arange(1, 13))
    else:
        pose = 0.4 * np.sin(np.arange(45) * 0.7)
        params["handPose"] = pose.tolist()
    js = run_viewer("mano", side, model_dir, params, tmp_path)
    out = MANO.from_dict(data, side=side)(
        betas=betas,
        hand_pose=pose,
        use_pca=pose_mode == "pca",
        global_orient=orient,
        flat_hand_mean=flat_hand_mean,
        fingertips=True,
    )
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), data["f"])
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=1e-12)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=1e-12)


@pytest.mark.parametrize("variant", ["body", "right-hand", "left-hand"])
@pytest.mark.parametrize("correctives", [False, True])
def test_mhr_viewer_matches_python(tmp_path, variant, correctives):
    rig, lod = make_dummy_mhr()
    model_dir = tmp_path / "models" / "mhr" / "assets"
    model_dir.mkdir(parents=True)
    np.savez(model_dir / "rig.npz", **rig)
    np.savez(model_dir / "lod1.npz", **lod)

    rng = np.random.default_rng(7)
    params = {
        "identity": rng.normal(size=NUM_IDENTITY).tolist(),
        "expression": rng.normal(size=NUM_EXPRESSION).tolist(),
        "model": (rng.normal(size=NUM_MODEL_PARAMS) * 0.5).tolist(),
        "poseCorrectives": correctives,
    }
    js = run_viewer("mhr", variant, tmp_path / "models", params, tmp_path)
    out = MHR.from_arrays(rig, lod)(
        identity=params["identity"],
        model_parameters=params["model"],
        expression=params["expression"],
        apply_correctives=correctives,
    )
    idx = np.asarray(js["vertexIndices"])
    assert idx.size > 0
    # float32 assets: the two implementations agree to float32 precision (metres).
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0, idx], atol=1e-5)


@pytest.mark.parametrize("variant", ["male", "female", "right-hand", "left-hand"])
def test_smplh_viewer_matches_python(tmp_path, variant):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    data = {g: make_dummy_smplh_dict(seed=i) for i, g in enumerate(["male", "female"])}
    for gender, d in data.items():
        with open(model_dir / f"SMPLH_{gender}.pkl", "wb") as f:
            pickle.dump(d, f, protocol=2)
    rng = np.random.default_rng(1)
    params = {
        "betas": rng.normal(size=10).tolist(),
        "globalOrient": (0.3 * rng.normal(size=3)).tolist(),
        "bodyPose": (0.3 * rng.normal(size=63)).tolist(),
        "leftHandPose": (0.3 * rng.normal(size=45)).tolist(),
        "rightHandPose": (0.3 * rng.normal(size=45)).tolist(),
    }
    js = run_viewer("smplh", variant, model_dir, params, tmp_path)
    gender = "female" if variant == "female" else "male"
    out = SMPLH.from_dict(data[gender], gender=gender)(
        betas=params["betas"],
        global_orient=params["globalOrient"],
        body_pose=params["bodyPose"],
        left_hand_pose=params["leftHandPose"],
        right_hand_pose=params["rightHandPose"],
    )
    idx = js["vertexIndices"]
    expected = out.vertices[0] if idx is None else out.vertices[0, idx]
    if idx is not None:
        assert 0 < len(idx) < out.vertices.shape[1]
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), expected, atol=1e-12)


@pytest.mark.parametrize("gender", ["neutral", "male", "female"])
@pytest.mark.parametrize("protocol", [0, 2])
def test_smpl_viewer_matches_python(tmp_path, gender, protocol):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    data = make_dummy_smpl_dict(seed=3)
    # The official SMPL v1.1.0 files are protocol 0 pickles with a sparse J_regressor.
    pickled = dict(data, J_regressor=scipy.sparse.csc_matrix(data["J_regressor"]))
    name = {"neutral": "neutral", "male": "m", "female": "f"}[gender]
    with open(model_dir / f"basicmodel_{name}_lbs_10_207_0_v1.1.0.pkl", "wb") as f:
        pickle.dump(pickled, f, protocol=protocol)
    rng = np.random.default_rng(2)
    params = {
        "betas": rng.normal(size=10).tolist(),
        "globalOrient": (0.3 * rng.normal(size=3)).tolist(),
        "bodyPose": (0.3 * rng.normal(size=69)).tolist(),
    }
    js = run_viewer("smpl", gender, model_dir, params, tmp_path)
    out = SMPL.from_dict(data, gender=gender)(
        betas=params["betas"], global_orient=params["globalOrient"], body_pose=params["bodyPose"]
    )
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=1e-12)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=1e-12)


@pytest.mark.parametrize("variant", ["neutral", "male", "right-hand", "left-hand"])
@pytest.mark.parametrize("flat_hand_mean", [False, True])
def test_smplx_viewer_matches_python(tmp_path, variant, flat_hand_mean):
    model_dir = tmp_path / "models"
    gender = "male" if variant == "male" else "neutral"
    write_dummy_smplx(model_dir, gender)
    rng = np.random.default_rng(4)
    params = {
        "betas": rng.normal(size=10).tolist(),
        "expression": rng.normal(size=10).tolist(),
        "globalOrient": (0.3 * rng.normal(size=3)).tolist(),
        "bodyPose": (0.3 * rng.normal(size=63)).tolist(),
        "jawPose": (0.2 * rng.normal(size=3)).tolist(),
        "leftHandPose": (0.3 * rng.normal(size=45)).tolist(),
        "rightHandPose": (0.3 * rng.normal(size=45)).tolist(),
        "flatHandMean": flat_hand_mean,
    }
    js = run_viewer("smplx", variant, model_dir, params, tmp_path)
    out = SMPLX(gender, model_dir=model_dir)(
        betas=params["betas"],
        expression=params["expression"],
        global_orient=params["globalOrient"],
        body_pose=params["bodyPose"],
        jaw_pose=params["jawPose"],
        left_hand_pose=params["leftHandPose"],
        right_hand_pose=params["rightHandPose"],
        flat_hand_mean=flat_hand_mean,
    )
    idx = js["vertexIndices"]
    expected = out.vertices[0] if idx is None else out.vertices[0, idx]
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), expected, atol=1e-6)


@pytest.mark.parametrize("side", ["left", "right"])
def test_umetrack_viewer_matches_python(tmp_path, side):
    data = make_dummy_umetrack_dict(n_verts=100)
    model_dir = tmp_path / "models" / "UmeTrack" / "dataset"
    model_dir.mkdir(parents=True)
    (model_dir / "generic_hand_model.json").write_text(json.dumps(data))
    rng = np.random.default_rng(5)
    params = {
        "jointAngles": rng.uniform(-0.8, 0.8, size=20).tolist(),
        "globalOrient": (0.5 * rng.normal(size=3)).tolist(),
        "handScale": [1.2],
    }
    js = run_viewer("umetrack", side, tmp_path / "models", params, tmp_path)
    out = UmeTrack.from_dict(data, side=side)(
        joint_angles=params["jointAngles"], global_orient=params["globalOrient"], hand_scale=1.2
    )
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), out.faces)
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=1e-12)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=1e-12)


def _nimble_case(seed: int, pose_mode: str, mesh: str, flat_hand_mean: bool) -> tuple[dict, dict]:
    """Viewer parameters and the matching arguments of the Python model."""
    rng = np.random.default_rng(seed)
    betas = rng.normal(size=20)
    orient = 0.5 * rng.normal(size=3)
    params = {
        "betas": betas.tolist(),
        "globalOrient": orient.tolist(),
        "poseMode": pose_mode,
        "flatHandMean": flat_hand_mean,
        "mesh": mesh,
    }
    kwargs = {
        "betas": betas,
        "global_orient": orient,
        "flat_hand_mean": flat_hand_mean,
        "mesh": mesh,
    }
    if pose_mode == "pca":
        # Components beyond numPca must be ignored.
        pca = rng.normal(size=57)
        params.update(pca=pca.tolist(), numPca=12)
        kwargs.update(hand_pose=pca[:12], use_pca=True)
    else:
        pose = 0.4 * rng.normal(size=57)
        params["handPose"] = pose.tolist()
        kwargs["hand_pose"] = pose
    return params, kwargs


def _check_nimble(js: dict, out, atol: float) -> None:
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), out.faces)
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=atol)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=atol)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize(
    ("pose_mode", "mesh", "flat_hand_mean"),
    [("pca", "skin", False), ("full", "all", True), ("full", "muscle", False)],
)
def test_nimble_viewer_matches_python(tmp_path, side, pose_mode, mesh, flat_hand_mean):
    data = make_dummy_nimble_dict()
    model_dir = tmp_path / "models" / "nimble" / "assets"
    model_dir.mkdir(parents=True)
    with open(model_dir / "NIMBLE_DICT_9137.pkl", "wb") as f:
        pickle.dump(data, f, protocol=4)
    params, kwargs = _nimble_case(7, pose_mode, mesh, flat_hand_mean)
    js = run_viewer("nimble", side, tmp_path / "models", params, tmp_path)
    _check_nimble(js, NIMBLE.from_dict(data, side=side)(**kwargs), atol=1e-12)


def test_nimble_viewer_reads_pickled_torch_tensors(tmp_path):
    """The official file holds torch tensors, some of them views that are not contiguous."""
    torch = pytest.importorskip("torch")
    data = make_dummy_nimble_dict()
    n = data["vert"].shape[0]
    tensors = {
        k: torch.tensor(v, dtype=torch.float64 if v.dtype.kind == "f" else torch.int64)
        for k, v in data.items()
        if k not in ("bone_v_sep", "skin_v_sep", "skin_v_surface_mask", "skin_v_gd")
    }
    tensors["pose_basis"] = tensors["pose_basis"].T.contiguous().T
    padded = torch.cat([tensors["shape_basis"].T, torch.zeros(3 * n, 4, dtype=torch.float64)], 1)
    tensors["shape_basis"] = padded.T[:20]
    tensors["pose_mean"] = torch.cat([torch.zeros(5, dtype=torch.float64), tensors["pose_mean"]])[
        5:
    ]
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    with open(model_dir / "NIMBLE_DICT_9137.pkl", "wb") as f:
        pickle.dump({**data, **tensors}, f, protocol=4)
    params, kwargs = _nimble_case(8, "pca", "skin", False)
    js = run_viewer("nimble", "right", model_dir, params, tmp_path)
    _check_nimble(js, NIMBLE.from_dict(data)(**kwargs), atol=1e-12)
    np.testing.assert_allclose(
        NIMBLE(model_dir=model_dir)(**kwargs).vertices[0],
        np.reshape(js["vertices"], (-1, 3)),
        atol=1e-12,
    )


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("mesh", ["skin", "all", "muscle"])
def test_nimble_viewer_collision_matches_python(tmp_path, side, mesh):
    data = make_dummy_nimble_dict()
    model_dir = tmp_path / "models" / "nimble" / "assets"
    model_dir.mkdir(parents=True)
    with open(model_dir / "NIMBLE_DICT_9137.pkl", "wb") as f:
        pickle.dump(data, f, protocol=4)
    model = NIMBLE.from_dict(data, side=side)
    moved = 0
    for seed in (7, 8, 9):
        params, kwargs = _nimble_case(seed, "pca", mesh, False)
        params["handleCollision"] = True
        js = run_viewer("nimble", side, tmp_path / "models", params, tmp_path)
        assert js["status"] == ""
        out = model(**kwargs, handle_collision=True)
        _check_nimble(js, out, atol=1e-12)
        moved += int(np.abs(out.vertices - model(**kwargs).vertices).max() > 1e-6)
    assert moved > 0 or mesh == "muscle"  # the step does something in these cases


@pytest.mark.parametrize("side", ["right", "left"])
def test_nimble_viewer_collision_matches_python_on_the_real_model(tmp_path, side):
    """Reads the whole file for the geodesic distances."""
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_DICT_9137.pkl")
    params, kwargs = _nimble_case(9, "pca", "all", False)
    params["handleCollision"] = True
    params["pca"] = [2.0 * x for x in params["pca"]]  # far from the mean: the skin collides
    kwargs["hand_pose"] = 2.0 * kwargs["hand_pose"]
    js = run_viewer("nimble", side, root / "nimble", params, tmp_path)
    model = NIMBLE(side=side, model_dir=root)
    out = model(**kwargs, handle_collision=True)
    assert np.abs(out.vertices - model(**kwargs).vertices).max() > 1e-3
    _check_nimble(js, out, atol=1e-9)


@pytest.mark.parametrize("side", ["right", "left"])
def test_nimble_viewer_matches_python_on_the_real_model(tmp_path, side):
    """Also covers reading only the first part of the file (it is larger than one read)."""
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_DICT_9137.pkl")
    params, kwargs = _nimble_case(9, "pca", "skin", False)
    js = run_viewer("nimble", side, root / "nimble", params, tmp_path)
    _check_nimble(js, NIMBLE(side=side, model_dir=root)(**kwargs), atol=1e-9)


def _pixels(image: np.ndarray, indices: list[int]) -> np.ndarray:
    """RGBA bytes of an RGB image in [0, 1] at flat pixel indices."""
    rgb = np.round(image.reshape(-1, 3)[indices] * 255)
    return np.concatenate([rgb, np.full((len(indices), 1), 255.0)], axis=1)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("which", ["diffuse", "normal", "specular"])
def test_nimble_viewer_texture_matches_python(tmp_path, side, which):
    data = make_dummy_nimble_dict()
    texture, lines = make_dummy_texture(), make_dummy_uv_lines(data)
    model_dir = tmp_path / "models" / "nimble" / "assets"
    model_dir.mkdir(parents=True)
    for name, value in (
        ("NIMBLE_DICT_9137.pkl", data),
        ("NIMBLE_TEX_DICT.pkl", texture),
        ("NIMBLE_TEX_FUV.pkl", lines),
    ):
        with open(model_dir / name, "wb") as f:
            pickle.dump(value, f, protocol=4)
    params, kwargs = _nimble_case(7, "pca", "skin", False)
    coefficients = np.random.default_rng(3).normal(size=10)
    indices = list(range(TEX_SIDE * TEX_SIDE))
    params.update(texture=which, textureCoeffs=coefficients.tolist(), texturePixels=indices)
    js = run_viewer("nimble", side, tmp_path / "models", params, tmp_path)
    model = NIMBLE.from_dict(data, side=side, texture_data=texture, uv_lines=lines)
    _check_nimble(js, model(**kwargs), atol=1e-12)
    assert js["status"] == ""
    np.testing.assert_allclose(np.reshape(js["uv"]["coords"], (-1, 2)), model.uvs, atol=1e-6)
    np.testing.assert_array_equal(np.reshape(js["uv"]["faces"], (-1, 3)), model.uv_faces)
    assert (js["texture"]["width"], js["texture"]["height"]) == (TEX_SIDE, TEX_SIDE)
    image = getattr(model.texture(coefficients, maps=(which,)), which)[0]
    # A byte may round the other way: the viewer adds the float32 values in double precision.
    np.testing.assert_allclose(js["texture"]["pixels"], _pixels(image, indices), atol=1)

    # With all layers the skin keeps its texture: the faces before it have no UV of their own.
    params["mesh"] = "all"
    both = run_viewer("nimble", side, tmp_path / "models", params, tmp_path)
    assert both["texture"]["pixels"] == js["texture"]["pixels"]
    faces = np.reshape(both["uv"]["faces"], (-1, 3))
    assert len(faces) == len(both["faces"]) // 3
    np.testing.assert_array_equal(faces[-len(model.uv_faces) :], model.uv_faces)
    assert not faces[: -len(model.uv_faces)].any()
    # No texture on the other meshes, nor without the texture files.
    params["mesh"] = "muscle"
    assert run_viewer("nimble", side, tmp_path / "models", params, tmp_path)["texture"] is None
    (model_dir / "NIMBLE_TEX_FUV.pkl").rename(model_dir / "elsewhere.pkl")
    params["mesh"] = "skin"
    assert run_viewer("nimble", side, tmp_path / "models", params, tmp_path)["texture"] is None


def test_nimble_viewer_texture_matches_python_on_the_real_model(tmp_path):
    """Reads the texture file only as far as the diffuse map."""
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_TEX_DICT.pkl")
    real_model_dir_or_skip("nimble/assets/NIMBLE_TEX_FUV.pkl")
    params, kwargs = _nimble_case(9, "pca", "skin", False)
    coefficients = [0.4, -0.3, 0.5, 0.0, 0.2]
    indices = np.random.default_rng(0).integers(0, 1024 * 1024, size=500).tolist()
    params.update(texture="diffuse", textureCoeffs=coefficients, texturePixels=indices)
    js = run_viewer("nimble", "right", root / "nimble", params, tmp_path)
    model = NIMBLE(model_dir=root)
    _check_nimble(js, model(**kwargs), atol=1e-9)
    np.testing.assert_allclose(np.reshape(js["uv"]["coords"], (-1, 2)), model.uvs, atol=1e-6)
    np.testing.assert_array_equal(np.reshape(js["uv"]["faces"], (-1, 3)), model.uv_faces)
    image = model.texture(np.array(coefficients), maps=("diffuse",)).diffuse[0]
    np.testing.assert_allclose(js["texture"]["pixels"], _pixels(image, indices), atol=1)


def _piano_case(seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    betas = np.r_[rng.normal(size=30) * 100.0, np.zeros(3)]
    pose, orient = 0.4 * rng.normal(size=57), 0.5 * rng.normal(size=3)
    params = {"betas": betas.tolist(), "handPose": pose.tolist(), "globalOrient": orient.tolist()}
    return params, {"betas": betas, "hand_pose": pose, "global_orient": orient}


def _uhm_case(seed: int, correctives: bool = True) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    code, pose, orient = rng.normal(size=32), 0.3 * rng.normal(size=69), 0.5 * rng.normal(size=3)
    params = {
        "idCode": code.tolist(),
        "handPose": pose.tolist(),
        "globalOrient": orient.tolist(),
        "poseCorrectives": correctives,
    }
    kwargs = {"id_code": code, "hand_pose": pose, "global_orient": orient}
    return params, {**kwargs, "apply_correctives": correctives}


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("correctives", [True, False])
def test_uhm_viewer_matches_python(tmp_path, side, correctives):
    torch = pytest.importorskip("torch")
    template, state = make_dummy_uhm()
    model_dir = tmp_path / "models" / "uhm"
    model_dir.mkdir(parents=True)
    write_uhm_template(model_dir, template)
    torch.save({k: torch.from_numpy(v) for k, v in state.items()}, model_dir / "ckpt.pth")
    params, kwargs = _uhm_case(7, correctives)
    js = run_viewer("uhm", side, tmp_path / "models", params, tmp_path)
    _check_nimble(js, UHM.from_dict(template, state, side=side)(**kwargs), atol=1e-12)


@pytest.mark.parametrize("side", ["right", "left"])
def test_uhm_viewer_matches_python_on_the_real_model(tmp_path, side):
    root = real_model_dir_or_skip("uhm/ckpt.pth")
    params, kwargs = _uhm_case(9)
    js = run_viewer("uhm", side, root / "uhm", params, tmp_path)
    _check_nimble(js, UHM(side=side, model_dir=root)(**kwargs), atol=1e-7)


@pytest.mark.parametrize("side", ["right", "left"])
def test_piano_viewer_matches_python(tmp_path, side):
    data = make_dummy_piano_dict()
    model_dir = tmp_path / "models" / "piano" / "piano_model"
    model_dir.mkdir(parents=True)
    with open(model_dir / "PIANO_RIGHT_dict.pkl", "wb") as f:
        pickle.dump(data, f, protocol=4)
    params, kwargs = _piano_case(7)
    js = run_viewer("piano", side, tmp_path / "models", params, tmp_path)
    _check_nimble(js, PIANO.from_dict(data, side=side)(**kwargs), atol=1e-12)


@pytest.mark.parametrize("side", ["right", "left"])
def test_piano_viewer_matches_python_on_the_real_model(tmp_path, side):
    root = real_model_dir_or_skip("piano/piano_model/PIANO_RIGHT_dict.pkl")
    params, kwargs = _piano_case(9)
    js = run_viewer("piano", side, root / "piano", params, tmp_path)
    _check_nimble(js, PIANO(side=side, model_dir=root)(**kwargs), atol=1e-9)


GNM_VARIANTS = {
    "body": {"part": "body"},
    "right-hand": {"side": "right"},
    "left-hand": {"side": "left"},
}


def _check_gnm(model: GNM, variant: str, model_dir: Path, tmp_path: Path, atol: float) -> None:
    params = random_gnm_params(model, np.random.default_rng(11), batch=1, scale=0.4)
    del params["transl"]  # the viewer has none
    viewer_names = {
        "hand_pose": "handPose",
        "body_pose": "bodyPose",
        "global_orient": "globalOrient",
    }
    given = {viewer_names.get(k, k): v[0].tolist() for k, v in params.items()}
    js = run_viewer("gnm", variant, model_dir, given, tmp_path)
    out = model(**params)
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), out.faces)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=atol)
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=atol)


@pytest.mark.parametrize("variant", GNM_VARIANTS)
def test_gnm_viewer_matches_python(tmp_path, variant):
    data = make_dummy_gnm()
    model_dir = tmp_path / "models" / "gnm" / "v4_0"
    model_dir.mkdir(parents=True)
    np.savez_compressed(model_dir / "gnm_body.npz", **data)
    model = GNM.from_arrays(data, **GNM_VARIANTS[variant])
    _check_gnm(model, variant, tmp_path / "models", tmp_path, atol=1e-9)


@pytest.mark.parametrize("variant", GNM_VARIANTS)
def test_gnm_viewer_matches_python_on_the_real_model(tmp_path, variant):
    root = real_model_dir_or_skip("gnm/v4_0/gnm_body.npz")
    model = GNM(model_dir=root, **GNM_VARIANTS[variant])
    _check_gnm(model, variant, root / "gnm", tmp_path, atol=1e-9)


def _html_case(seed: int) -> tuple[dict, dict]:
    rng = np.random.default_rng(seed)
    betas, pose, orient = rng.normal(size=10), 0.3 * rng.normal(size=45), rng.normal(size=3)
    params = {
        "betas": betas.tolist(),
        "poseMode": "full",
        "handPose": pose.tolist(),
        "globalOrient": orient.tolist(),
        "flatHandMean": False,
    }
    kwargs = {"betas": betas, "hand_pose": pose, "global_orient": orient, "fingertips": True}
    return params, kwargs


def _html_pixels(index_map: np.ndarray) -> list[int]:
    """Flat indices (row by row) of the pixels that a texture space of HTML has values for."""
    rest = np.unique(np.asarray(index_map) % (1024 * 1024))
    return (rest % 1024 * 1024 + rest // 1024).tolist()


def _check_html(js: dict, model: HTML, kwargs: dict, atol: float) -> None:
    out = model(**kwargs)
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), model.faces)
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=atol)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=atol)
    np.testing.assert_allclose(np.reshape(js["uv"]["coords"], (-1, 2)), model.uvs, atol=1e-6)
    np.testing.assert_array_equal(np.reshape(js["uv"]["faces"], (-1, 3)), model.uv_faces)
    assert (js["texture"]["width"], js["texture"]["height"]) == (1024, 1024)
    assert js["status"] == ""


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("which", ["sr", "wosr"])
def test_html_viewer_matches_python(tmp_path, side, which):
    data = make_dummy_mano_dict(n_verts=778)
    uv = make_dummy_html_uv(data)
    spaces = {True: make_dummy_html_texture(0), False: make_dummy_html_texture(1)}
    root = tmp_path / "models"
    basis = root / "html" / "HTML_release_both_hands" / "TextureBasis"
    files = {
        root / "mano_v1_2" / "models" / f"MANO_{side.upper()}.pkl": data,
        basis / f"uvs_{side}.pkl": uv,
        basis / "model_sr" / "model.pkl": spaces[True],
        basis / "model_wosr" / "model.pkl": spaces[False],
    }
    for path, content in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(content, f, protocol=2)

    params, kwargs = _html_case(3)
    space = spaces[which == "sr"]
    indices = _html_pixels(space["index_map"]) + [0, 5000]  # the last two have no texture
    coefficients = np.random.default_rng(4).normal(size=5)
    params.update(
        texture=which, textureCoeffs=coefficients.tolist(), numTexture=10, texturePixels=indices
    )
    js = run_viewer("html", side, root, params, tmp_path)
    model = HTML.from_dict(data, uv, side=side, textures=spaces)
    _check_html(js, model, kwargs, atol=1e-12)
    image = model.texture(coefficients, shading_removal=which == "sr")[0]
    np.testing.assert_allclose(js["texture"]["pixels"], _pixels(image, indices), atol=1)
    assert js["texture"]["pixels"][-1] == [0, 0, 0, 255]

    # Only the first `numTexture` coefficients are used.
    params.update(numTexture=2)
    fewer = run_viewer("html", side, root, params, tmp_path)
    image = model.texture(coefficients[:2], shading_removal=which == "sr")[0]
    np.testing.assert_allclose(fewer["texture"]["pixels"], _pixels(image, indices), atol=1)

    # Without a texture the hand is that of MANO; without the UV file there is no HTML.
    params.update(texture="off")
    off = run_viewer("html", side, root, params, tmp_path)
    assert off["texture"] is None and off["vertices"] == js["vertices"]
    (basis / f"uvs_{side}.pkl").unlink()
    with pytest.raises(subprocess.CalledProcessError):
        run_viewer("html", side, root, params, tmp_path)


@pytest.mark.parametrize("side", ["right", "left"])
def test_html_viewer_matches_python_on_the_real_model(tmp_path, side):
    root = real_model_dir_or_skip("html/HTML_release_both_hands/TextureBasis/uvs_right.pkl")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    params, kwargs = _html_case(5)
    coefficients = [2.0, -1.0, 1.0, 2.0, 3.0, -1.0]
    indices = np.random.default_rng(0).integers(0, 1024 * 1024, size=2000).tolist()
    params.update(texture="sr", textureCoeffs=coefficients, texturePixels=indices)
    js = run_viewer("html", side, root, params, tmp_path)
    model = HTML(side=side, model_dir=root)
    _check_html(js, model, kwargs, atol=1e-9)
    image = model.texture(np.array(coefficients))[0]
    np.testing.assert_allclose(js["texture"]["pixels"], _pixels(image, indices), atol=1)


def _check_dart(js: dict, model: DART, kwargs: dict, atol: float) -> None:
    out = model(**kwargs)
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), model.faces)
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=atol)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=atol)
    np.testing.assert_allclose(np.reshape(js["uv"]["coords"], (-1, 2)), model.uvs, atol=1e-6)
    np.testing.assert_array_equal(np.reshape(js["uv"]["faces"], (-1, 3)), model.uv_faces)


# The images are decoded by the browser, so they are not read here.
@pytest.mark.parametrize("side", ["right", "left"])
def test_dart_viewer_matches_python(tmp_path, side):
    data = make_dummy_mano_dict(n_verts=778)
    mesh = make_dummy_dart_mesh(data)
    root = tmp_path / "models"
    write_dummy_dart(root, data, mesh, side)
    params, kwargs = _html_case(3)
    params.update(textureSet="off")
    js = run_viewer("dart", side, root, params, tmp_path)
    _check_dart(js, DART.from_dict(data, mesh, side=side), kwargs, atol=1e-12)

    if side == "left":  # a mirrored hand, so that the accessories are next to its skin
        data = {**data, "v_template": data["v_template"] * [-1.0, 1.0, 1.0]}
        (root / "mano_v1_2" / "models" / "MANO_LEFT.pkl").write_bytes(pickle.dumps(data))
    write_dummy_accessories(root, mesh)
    names = {"watch": "man01", "glove": "lace01_2"}
    _check_dart_accessories(DART(side=side, model_dir=root), names, kwargs, params, tmp_path, 1e-12)


def _check_dart_accessories(
    model: DART, names: dict, kwargs: dict, params: dict, tmp_path: Path, atol: float
) -> None:
    """The viewer draws the hand and what it wears as one mesh. ``names``: in the order of
    the viewer."""
    params = {**params, **{f"accessory:{kind}": name for kind, name in names.items()}}
    js = run_viewer("dart", model.side, model.path.parents[2], params, tmp_path)
    worn = [model.accessory(f"{kind}/{name}") for kind, name in names.items()]
    vertices = [m(**kwargs).vertices[0] for m in (model, *worn)]
    np.testing.assert_allclose(
        np.reshape(js["vertices"], (-1, 3)), np.concatenate(vertices), atol=atol
    )
    starts = np.cumsum([0, *(len(v) for v in vertices[:-1])])
    faces = np.concatenate([m.faces + s for m, s in zip((model, *worn), starts)])
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), faces)
    coords, uv_faces = (
        np.reshape(js["uv"]["coords"], (-1, 2)),
        np.reshape(js["uv"]["faces"], (-1, 3)),
    )
    expected = np.concatenate([m.uvs[m.uv_faces] for m in (model, *worn)])
    np.testing.assert_allclose(coords[uv_faces], expected, atol=1e-6)


@pytest.mark.parametrize("side", ["right", "left"])
def test_dart_viewer_matches_python_on_the_real_model(tmp_path, side):
    root = real_model_dir_or_skip("dart/template mesh/mano++ template/hand_01.obj")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    params, kwargs = _html_case(5)
    params.update(textureSet="off")
    js = run_viewer("dart", side, root, params, tmp_path)
    model = DART(side=side, model_dir=root)
    _check_dart(js, model, kwargs, atol=1e-9)
    names = {"watch": "man01", "bracelet": "man05", "rings": "women03", "glove": "motor1"}
    _check_dart_accessories(model, names, kwargs, params, tmp_path, 1e-9)


def _farm_case(variant: str, seed: int) -> tuple[dict, dict]:
    """Parameters of the viewer and the same ones for the Python model."""
    rng = np.random.default_rng(seed)
    shape, orient = rng.normal(size=5), rng.normal(size=3)
    params = {"armShape": shape.tolist(), "globalOrient": orient.tolist()}
    kwargs = {"arm_shape": shape, "global_orient": orient}
    if variant != "arm":
        betas, pose = rng.normal(size=10), rng.normal(size=45) * 0.3
        wrist = rng.normal(size=3) * 0.5
        params |= {"betas": betas.tolist(), "poseMode": "full", "handPose": pose.tolist()}
        params |= {"flatHandMean": True, "wristPose": wrist.tolist()}
        kwargs |= {"betas": betas, "hand_pose": pose, "flat_hand_mean": True}
        kwargs |= {"wrist_pose": wrist, "fingertips": True}
    return params, kwargs


def _check_farm(js: dict, model: FARM, kwargs: dict, atol: float) -> None:
    out = model(**kwargs)
    np.testing.assert_allclose(np.reshape(js["vertices"], (-1, 3)), out.vertices[0], atol=atol)
    np.testing.assert_allclose(np.reshape(js["joints"], (-1, 3)), out.joints[0], atol=atol)
    np.testing.assert_array_equal(np.reshape(js["faces"], (-1, 3)), out.faces)


@pytest.mark.parametrize("variant", ["arm", "right", "left"])
def test_farm_viewer_matches_python(tmp_path, variant):
    data, mano = make_dummy_farm_dict(), make_dummy_mano_dict(n_verts=778)
    root = tmp_path / "models"
    write_dummy_farm(root / "farm" / "arm_model_param_data.npy", data)
    params, kwargs = _farm_case(variant, 11)
    if variant == "arm":
        model = FARMArm.from_dict(data)
    else:
        model = FARMLimb.from_dict(data, mano, side=variant)
        with open(root / f"MANO_{variant.upper()}.pkl", "wb") as f:
            pickle.dump(mano, f, protocol=2)
    js = run_viewer("farm", variant, root, params, tmp_path)
    _check_farm(js, model, kwargs, atol=1e-12)


@pytest.mark.parametrize("variant", ["arm", "right", "left"])
def test_farm_viewer_matches_python_on_the_real_model(tmp_path, variant):
    root = real_model_dir_or_skip("farm/arm_model_param_data.npy")
    options = {}
    if variant != "arm":
        real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
        options = {"part": "limb", "side": variant}
    params, kwargs = _farm_case(variant, 13)
    js = run_viewer("farm", variant, root, params, tmp_path)
    _check_farm(js, FARM(model_dir=root, **options), kwargs, atol=1e-9)
