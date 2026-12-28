from __future__ import annotations

import pickle

import numpy as np
import pytest
from PIL import Image
from scipy.spatial import cKDTree

from hand2hand import load_model
from hand2hand.io.obj import ObjMesh, load_obj
from hand2hand.models.dart import DART
from hand2hand.models.mano import MANO
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip
from tests.models.test_mano import make_dummy_mano_dict

RING = 6  # vertices around the edge of the dummy hand
MIRROR = np.array([-1.0, 1.0, 1.0])


def make_dummy_dart_mesh(data: dict, seed: int = 0, rings: int = 2) -> ObjMesh:
    """The mesh of a MANO dict with rings of vertices added to its first ``RING`` ones."""
    rng = np.random.default_rng(seed)
    count = len(data["v_template"])
    vertices, faces = [np.asarray(data["v_template"])], [np.asarray(data["f"], dtype=np.int64)]
    previous = np.arange(RING)
    for k in range(rings):
        new = count + k * RING + np.arange(RING)
        # Close to the vertex that each one continues.
        vertices.append(vertices[0][:RING] + (k + 1) * 1e-4 * rng.normal(size=(RING, 3)))
        a, b = np.roll(previous, -1), np.roll(new, -1)
        faces += [np.stack([previous, a, new], 1), np.stack([a, b, new], 1)]
        previous = new
    faces = np.concatenate(faces)
    uvs = rng.uniform(size=(count + rings * RING + 9, 2))  # more than vertices, as along seams
    return ObjMesh(
        vertices=np.concatenate(vertices),
        faces=faces,
        uvs=uvs,
        uv_faces=rng.integers(0, len(uvs), size=faces.shape),
    )


def make_dummy_accessory(mesh: ObjMesh, on: slice, seed: int = 0) -> ObjMesh:
    """A small mesh next to the vertices ``on`` of the hand."""
    rng = np.random.default_rng(seed)
    vertices = np.repeat(mesh.vertices[on], 2, axis=0)
    vertices = vertices + rng.normal(size=vertices.shape) * 1e-5
    uvs = rng.uniform(size=(len(vertices) + 3, 2))
    faces = rng.integers(0, len(vertices), size=(15, 3))
    return ObjMesh(vertices, faces, uvs, rng.integers(0, len(uvs), size=faces.shape))


def write_dummy_accessories(root, mesh: ObjMesh) -> None:
    """A watch (on the added vertices, which are at the wrist) and a lace glove."""
    folder = root / "dart" / "texture&accessories"
    write_obj(folder / "watch/man01/man01.obj", make_dummy_accessory(mesh, slice(-RING, None)))
    write_obj(folder / "glove/lace/lace.obj", make_dummy_accessory(mesh, slice(0, None)))
    pixels = np.random.default_rng(0).integers(0, 256, size=(4, 4, 4), dtype=np.uint8)
    for name in ("watch/man01/man01", "watch/man01/man01_demo", "glove/lace/lace01/lace01_2"):
        path = folder / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path)


def write_dummy_dart(root, data: dict, mesh: ObjMesh, side: str = "right") -> None:
    path = root / "mano_v1_2" / "models" / f"MANO_{side.upper()}.pkl"
    path.parent.mkdir(parents=True)
    path.write_bytes(pickle.dumps(data, protocol=2))
    write_obj(root / "dart" / "template mesh" / "mano++ template" / "hand_01.obj", mesh)


def write_obj(path, mesh: ObjMesh) -> None:
    lines = [f"v {x!r} {y!r} {z!r}" for x, y, z in mesh.vertices.tolist()]
    lines += [f"vt {u!r} {v!r}" for u, v in mesh.uvs.tolist()]
    for face, uv in zip((mesh.faces + 1).tolist(), (mesh.uv_faces + 1).tolist()):
        lines.append("f " + " ".join(f"{a}/{b}" for a, b in zip(face, uv)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


@pytest.fixture
def data() -> dict:
    return make_dummy_mano_dict()


def _params(seed: int = 1, batch: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "betas": rng.normal(size=(batch, 10)),
        "hand_pose": rng.normal(size=(batch, 45)) * 0.3,
        "global_orient": rng.normal(size=(batch, 3)),
        "transl": rng.normal(size=(batch, 3)),
    }


@pytest.mark.parametrize("side", ["right", "left"])
def test_hand_is_that_of_mano(data, side):
    mesh = make_dummy_dart_mesh(data)
    if side == "left":  # the file is a right hand
        data = {**data, "v_template": data["v_template"] * MIRROR}
    model, mano = DART.from_dict(data, mesh, side=side), MANO.from_dict(data, side=side)
    count = mano.num_vertices
    out, ref = model(**_params()), mano(**_params())
    assert model.num_vertices == count + 2 * RING and model.info.name == "dart"
    np.testing.assert_allclose(out.vertices[:, :count], ref.vertices, atol=1e-12)
    np.testing.assert_allclose(out.joints, ref.joints, atol=1e-12)
    tips = model(**_params(), fingertips="model").joints
    np.testing.assert_allclose(tips, mano(**_params(), fingertips="model").joints, atol=1e-12)


def test_added_vertices_follow_the_wrist(data):
    model = DART.from_dict(data, make_dummy_dart_mesh(data))
    count = len(data["v_template"])
    rest = model(flat_hand_mean=True).vertices[0, count:]
    np.testing.assert_allclose(rest, model.v_template[count:], atol=1e-12)
    # The fingers do not move them, and a change of shape moves them as the edge.
    bent = model(hand_pose=np.random.default_rng(0).normal(size=45)).vertices[0, count:]
    np.testing.assert_allclose(bent, rest, atol=1e-12)
    betas = np.random.default_rng(1).normal(size=10)
    moved = model.shapedirs @ betas
    for ring in (0, 1):
        added = moved[count + ring * RING :][:RING]
        np.testing.assert_allclose(added, moved[:RING], atol=1e-12)


def test_left_hand_is_the_mirror_image(data):
    mesh = make_dummy_dart_mesh(data)
    right = DART.from_dict(data, mesh)
    left = DART.from_dict(data, mesh, side="left")
    np.testing.assert_allclose(left.v_template, right.v_template * MIRROR)
    # Same triangles facing outwards, and the same point of the image at each corner.
    np.testing.assert_array_equal(left.faces, right.faces[:, ::-1])
    np.testing.assert_array_equal(left.uv_faces, right.uv_faces[:, ::-1])


def test_rejects_other_meshes(data):
    mesh = make_dummy_dart_mesh(data)
    with pytest.raises(ValueError, match="Not the template"):
        DART.from_dict(data, make_dummy_dart_mesh(data, rings=0))
    with pytest.raises(ValueError, match="no UV"):
        DART.from_dict(data, ObjMesh(vertices=mesh.vertices, faces=mesh.faces))
    mesh.faces, mesh.uv_faces = mesh.faces[:20], mesh.uv_faces[:20]
    with pytest.raises(ValueError, match="not joined"):
        DART.from_dict(data, mesh)


def test_loads_the_official_layout(tmp_path, data):
    mesh = make_dummy_dart_mesh(data)
    mano = tmp_path / "mano_v1_2" / "models" / "MANO_RIGHT.pkl"
    mano.parent.mkdir(parents=True)
    mano.write_bytes(pickle.dumps(data, protocol=2))
    with pytest.raises(ModelNotFoundError, match="DART"):
        load_model("dart", model_dir=tmp_path)
    write_obj(tmp_path / "dart" / "template mesh" / "mano++ template" / "hand_01.obj", mesh)
    model = load_model("dart", model_dir=tmp_path)
    np.testing.assert_allclose(model.v_template, mesh.vertices)
    np.testing.assert_array_equal(model.uvs, mesh.uvs)
    assert model.textures == {}
    with pytest.raises(ModelNotFoundError, match="texture&accessories"):
        model.texture()

    pixels = np.random.default_rng(0).integers(0, 256, size=(4, 4, 3), dtype=np.uint8)
    textures = tmp_path / "dart" / "texture&accessories"
    names = [
        "basic/brown/tattoo/brown3_10",
        "basic/brown/tattoo/brown3_2",
        "basic/yellow/basic/yellow2_1",  # a picture of the hand
        "basic/yellow/basic/yellow2_3",
        "bandage/bandage01",
        "glove/basic/basicglove01",
        "glove/lace/lace01/lace01_1",  # for another mesh
        "watch/man01/man01",
    ]
    for name in names:
        path = textures / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels).save(path)
    model = load_model("dart", model_dir=tmp_path)
    assert model.textures == {
        "bandage": ("bandage01",),
        "brown/tattoo": ("brown3_2", "brown3_10"),
        "glove": ("basicglove01",),
        "yellow/basic": ("yellow2_3",),
    }
    image = model.texture("brown3_10")
    assert image.dtype == np.float32
    np.testing.assert_allclose(image, pixels / 255.0, atol=1e-7)
    assert model.texture().shape == (4, 4, 3)
    with pytest.raises(ValueError, match="yellow2_1"):
        model.texture("yellow2_1")


def _rigid_error(a: np.ndarray, b: np.ndarray, scale: float = 1.0) -> float:
    """How much the distances between the vertices differ, up to ``scale``."""
    gaps = [np.linalg.norm(v - v[:1], axis=-1) for v in (a, b)]
    return np.abs(gaps[0] * scale - gaps[1]).max()


def test_accessories(tmp_path, data):
    mesh = make_dummy_dart_mesh(data)
    write_dummy_dart(tmp_path, data, mesh)
    write_dummy_accessories(tmp_path, mesh)
    hand = load_model("dart", model_dir=tmp_path)
    assert hand.accessories == {"glove": ("glove/lace01_2",), "watch": ("watch/man01",)}
    with pytest.raises(ValueError, match="man07"):
        hand.accessory("watch/man07")

    watch, glove = hand.accessory("watch/man01"), hand.accessory("glove/lace01_2")
    assert watch.rigid and not glove.rigid
    for model in (watch, glove):
        params = _params()
        if model is watch:  # the random shape changes of the dummy are not rigid
            params["betas"] = np.zeros((2, 10))
        # At rest it is where the file has it.
        rest = model(flat_hand_mean=True)
        name = "watch/man01/man01" if model is watch else "glove/lace/lace"
        path = tmp_path / "dart" / "texture&accessories" / f"{name}.obj"
        np.testing.assert_allclose(rest.vertices[0], load_obj(path).vertices, atol=1e-12)
        out = model(**params, fingertips="model")
        assert out.vertices.shape == (2, model.num_vertices, 3)
        assert model.faces.max() < model.num_vertices and model.uv_faces.max() < len(model.uvs)
        # The joints are those of the hand, and it stays next to the skin that it is on.
        ref = hand(**params, fingertips="model")
        np.testing.assert_allclose(out.joints, ref.joints, atol=1e-12)
        skin = ref.vertices[:, -RING:] if model is watch else ref.vertices
        # A glove blends the skin around each vertex, which is random in the dummy.
        limit = 1e-4 if model is watch else 2e-3
        assert np.linalg.norm(out.vertices[:, ::2] - skin, axis=-1).max() < limit
        assert model.texture().shape == (4, 4, 4)
    params = _params()
    # A watch keeps its form, up to the size that the shape gives to it.
    rest = watch(flat_hand_mean=True).vertices[0]
    posed = watch(hand_pose=params["hand_pose"], global_orient=params["global_orient"])
    assert _rigid_error(rest, posed.vertices[0]) < 1e-12
    scale = 1 + params["betas"][0] @ watch._scales
    assert _rigid_error(rest, watch(**params).vertices[0], scale) < 1e-12


def test_accessories_with_torch(tmp_path, data):
    torch = pytest.importorskip("torch")
    mesh = make_dummy_dart_mesh(data)
    write_dummy_dart(tmp_path, data, mesh)
    write_dummy_accessories(tmp_path, mesh)
    hand = load_model("dart", model_dir=tmp_path)
    other = hand.to("torch", dtype=torch.float64)
    for name in ("watch/man01", "glove/lace01_2"):
        params = {k: torch.tensor(v, requires_grad=True) for k, v in _params().items()}
        out = other.accessory(name)(**params).vertices
        expected = hand.accessory(name)(**_params()).vertices
        np.testing.assert_allclose(out.detach().numpy(), expected, atol=1e-12)
        (out**2).sum().backward()
        assert all(torch.isfinite(v.grad).all() for v in params.values())


def test_real_accessories():
    root = real_model_dir_or_skip("dart/template mesh/mano++ template/hand_01.obj")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    hands = {side: DART(side=side, model_dir=root) for side in ("right", "left")}
    counts = {k: len(v) for k, v in hands["right"].accessories.items()}
    assert counts == {"bracelet": 10, "glove": 8, "rings": 10, "watch": 10, "wristband": 10}
    curl = np.zeros(45)
    curl[2::3] = 1.0  # all fingers bent
    soft = {"bracelet/man05", "glove/motor1"}
    # `watch/man01` has faces without UV coordinates.
    for name in ("rings/women03", "watch/man01", *sorted(soft)):
        right, left = hands["right"].accessory(name), hands["left"].accessory(name)
        assert right.rigid == (name not in soft)
        for pose in (np.zeros(45), curl):
            out = right(hand_pose=pose, flat_hand_mean=True).vertices[0]
            mirrored = pose.reshape(15, 3) * [1, -1, -1]
            other = left(hand_pose=mirrored.ravel(), flat_hand_mean=True).vertices[0]
            np.testing.assert_allclose(other, out * MIRROR, atol=1e-6)
            skin = hands["right"](hand_pose=pose, flat_hand_mean=True).vertices[0]
            assert cKDTree(skin).query(out)[0].max() < 0.025


@pytest.mark.parametrize("side", ["right", "left"])
def test_real_model(side):
    root = real_model_dir_or_skip("dart/template mesh/mano++ template/hand_01.obj")
    real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    model, mano = DART(side=side, model_dir=root), MANO(side=side, model_dir=root)
    assert model.num_vertices == 842 and model.faces.shape == model.uv_faces.shape == (1666, 3)
    assert {tuple(sorted(f)) for f in mano.faces.tolist()} == {
        tuple(sorted(f)) for f in model.faces[:1538].tolist()
    }
    params = {**_params(3), "fingertips": True}
    out, ref = model(**params), mano(**params)
    assert model.fingertip_vertex_ids == mano.fingertip_vertex_ids
    # The template differs from MANO at the edge of the wrist.
    error = np.linalg.norm(out.vertices[:, :778] - ref.vertices, axis=-1)
    assert np.median(error) < 5e-4 and error.max() < 6e-3
    assert np.linalg.norm(out.joints - ref.joints, axis=-1).max() < 5e-4
    # The added part goes on where the edge ends, for any shape.
    edges = np.concatenate([model.faces[1538:][:, [i, (i + 1) % 3]] for i in range(3)])
    lengths = np.linalg.norm(out.vertices[:, edges[:, 0]] - out.vertices[:, edges[:, 1]], axis=-1)
    assert lengths.max() < 0.03
    # Normals point outwards.
    corners = model.v_template[model.faces]
    volume = np.einsum("fi,fi->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2]))
    assert volume > 0
    assert sum(map(len, model.textures.values())) == 281
