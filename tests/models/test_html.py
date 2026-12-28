from __future__ import annotations

import pickle

import numpy as np
import pytest

from hand2hand import load_model
from hand2hand.models.html import HTML, TEXTURE_SIZE
from hand2hand.models.mano import MANO
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip
from tests.models.test_mano import make_dummy_mano_dict

N_COMPONENTS = 5


def make_dummy_uv(data: dict, seed: int = 0, extra: int = 9) -> dict:
    """Random UV coordinates for the faces of a MANO dict, in the layout of ``uvs_*.pkl``."""
    rng = np.random.default_rng(seed)
    count = len(data["v_template"]) + extra  # more than vertices, as along seams
    return {
        "verts_uvs": rng.uniform(size=(count, 2)),
        "faces_uvs": rng.integers(0, count, size=np.shape(data["f"])).astype(np.int64),
    }


def make_dummy_texture(seed: int = 0, pixels: int = 60) -> dict:
    """A random texture space in the layout of ``model.pkl``: values for a few pixels of
    the full-size image, the same pixels in each channel."""
    rng = np.random.default_rng(seed)
    area = TEXTURE_SIZE * TEXTURE_SIZE
    where = np.sort(rng.choice(area, size=pixels, replace=False))
    return {
        "basis": rng.normal(size=(3 * pixels, N_COMPONENTS)).astype(np.float32) * 20.0,
        "mean": rng.uniform(60.0, 200.0, size=3 * pixels).astype(np.float32),
        "index_map": np.concatenate([where, where + area, where + 2 * area]).astype(np.int64),
    }


@pytest.fixture
def data() -> dict:
    return make_dummy_mano_dict()


def test_geometry_is_that_of_mano(data):
    rng = np.random.default_rng(1)
    params = {"betas": rng.normal(size=(2, 10)), "hand_pose": rng.normal(size=(2, 45)) * 0.3}
    for side in ("right", "left"):
        model = HTML.from_dict(data, make_dummy_uv(data), side=side)
        out, ref = (
            model(**params, fingertips=True),
            MANO.from_dict(data, side=side)(**params, fingertips=True),
        )
        np.testing.assert_array_equal(out.vertices, ref.vertices)
        np.testing.assert_array_equal(out.joints, ref.joints)
        assert model.info.name == "html" and model.joint_names == MANO.joint_names


def test_uv(data):
    uv = make_dummy_uv(data)
    model = HTML.from_dict(data, uv)
    np.testing.assert_array_equal(model.uvs, uv["verts_uvs"])
    np.testing.assert_array_equal(model.uv_faces, uv["faces_uvs"])
    assert model.uv_faces.shape == model.faces.shape

    with pytest.raises(ValueError, match="faces"):
        HTML.from_dict(data, {**uv, "faces_uvs": uv["faces_uvs"][:-1]})
    with pytest.raises(ValueError, match="not there"):
        HTML.from_dict(data, {**uv, "faces_uvs": uv["faces_uvs"] + len(uv["verts_uvs"])})


def test_texture(data):
    spaces = {True: make_dummy_texture(0), False: make_dummy_texture(1)}
    model = HTML.from_dict(data, make_dummy_uv(data), textures=spaces)
    assert model.num_texture_coefficients() == N_COMPONENTS
    alpha = np.random.default_rng(2).normal(size=(2, N_COMPONENTS)).astype(np.float32)
    area = TEXTURE_SIZE * TEXTURE_SIZE
    for shading_removal, space in spaces.items():
        image = model.texture(alpha, shading_removal=shading_removal)
        assert image.shape == (2, TEXTURE_SIZE, TEXTURE_SIZE, 3) and image.dtype == np.float32
        # The file lists a channel column by column: index = channel, column, row.
        channel, rest = np.divmod(space["index_map"], area)
        column, row = np.divmod(rest, TEXTURE_SIZE)
        expected = np.clip((alpha @ space["basis"].T + space["mean"]) / 255.0, 0.0, 1.0)
        np.testing.assert_allclose(image[:, row, column, channel], expected, atol=1e-6)
        # Black everywhere else.
        assert np.count_nonzero(image[0]) <= len(space["index_map"])

    mean = model.texture()
    assert mean.shape[0] == 1
    np.testing.assert_array_equal(mean, model.texture(np.zeros(N_COMPONENTS)))
    # Coefficients that are not given are zero.
    np.testing.assert_allclose(
        model.texture(alpha[0, :2]),
        model.texture(np.r_[alpha[0, :2], np.zeros(N_COMPONENTS - 2, np.float32)]),
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="coefficients"):
        model.texture(np.zeros(N_COMPONENTS + 1))


def test_texture_is_shared_by_the_torch_model(data):
    pytest.importorskip("torch")
    model = HTML.from_dict(data, make_dummy_uv(data), textures={True: make_dummy_texture()})
    other = model.to("torch")
    assert other.backend == "torch"
    np.testing.assert_array_equal(other.texture(), model.texture())
    assert isinstance(other.uvs, np.ndarray)


def _write(path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=2)


def test_loads_the_official_layout(tmp_path, data):
    basis = tmp_path / "html" / "HTML_release_both_hands" / "TextureBasis"
    uv, space = make_dummy_uv(data), make_dummy_texture()
    _write(tmp_path / "mano_v1_2" / "models" / "MANO_LEFT.pkl", data)
    _write(basis / "uvs_left.pkl", uv)
    _write(basis / "model_sr" / "model.pkl", space)

    model = load_model("html", side="left", model_dir=tmp_path)
    assert isinstance(model, HTML) and model.side == "left"
    np.testing.assert_array_equal(model.uv_faces, uv["faces_uvs"])
    np.testing.assert_array_equal(
        model.texture(), HTML.from_dict(data, uv, textures={True: space}).texture()
    )
    # The other texture space is not there; the error says which file is missing.
    with pytest.raises(ModelNotFoundError, match="model_wosr"):
        model.texture(shading_removal=False)
    # No UV file for the right hand.
    with pytest.raises(ModelNotFoundError, match="uvs_right.pkl"):
        load_model("html", side="right", model_dir=tmp_path)

    # The MANO files may be elsewhere.
    _write(tmp_path / "elsewhere" / "MANO_LEFT.pkl", data)
    (tmp_path / "mano_v1_2" / "models" / "MANO_LEFT.pkl").unlink()
    with pytest.raises(ModelNotFoundError, match="MANO"):
        HTML(side="left", model_dir=tmp_path)
    assert HTML(side="left", model_dir=tmp_path, mano_dir=tmp_path / "elsewhere").side == "left"


def test_real_model():
    root = real_model_dir_or_skip("html/HTML_release_both_hands/TextureBasis/uvs_right.pkl")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    for side in ("right", "left"):
        model = HTML(side=side, model_dir=root)
        assert model.uvs.shape == (907, 2) and model.uv_faces.shape == (1538, 3)
        assert model.uvs.min() >= 0 and model.uvs.max() <= 1
        # A UV index stands for one vertex, but for a few on the seams.
        owners = {}
        for vertex, index in zip(model.faces.ravel(), model.uv_faces.ravel()):
            owners.setdefault(int(index), set()).add(int(vertex))
        assert sum(len(v) > 1 for v in owners.values()) < 10
    assert model.num_texture_coefficients() == 101
    image = model.texture()[0]
    assert image.shape == (1024, 1024, 3)
    # Every UV triangle lies on the part of the image that has a texture.
    rng = np.random.default_rng(0)
    weights = rng.dirichlet(np.ones(3), size=(len(model.uv_faces), 5))
    points = np.einsum("fsk,fkc->fsc", weights, model.uvs[model.uv_faces]).reshape(-1, 2)
    row = np.clip(((1 - points[:, 1]) * 1024).astype(int), 0, 1023)
    column = np.clip((points[:, 0] * 1024).astype(int), 0, 1023)
    assert (image[row, column].sum(axis=1) > 0).mean() > 0.999
    # Skin: more red than blue.
    lit = image[image.sum(axis=2) > 0]
    assert lit[:, 0].mean() > lit[:, 2].mean() + 0.1
    varied = model.texture(np.r_[2.0, -1.0, 1.0])[0]
    assert 0.01 < np.abs(varied - image).max() <= 1.0
    assert np.abs(model.texture(shading_removal=False)[0] - image).max() > 0.01
