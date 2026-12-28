from __future__ import annotations

import pickle

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix
from hand2hand.models.nimble import (
    JOINT_NAMES,
    MANO_JOINT_NAMES,
    NIMBLE,
    NUM_HAND_POSE,
    PARENTS,
)
from hand2hand.models.registry import load_model
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

MIRROR = np.array([-1.0, 1.0, 1.0])
N_BONE, N_MUSCLE, N_SKIN = 30, 20, 40
N = N_BONE + N_MUSCLE + N_SKIN


def make_dummy_nimble_dict(seed: int = 0) -> dict:
    """Random data in the layout of ``NIMBLE_DICT_9137.pkl`` (millimetres, no real data)."""
    rng = np.random.default_rng(seed)

    def rows(shape, density=0.3):
        w = rng.random(shape) * (rng.random(shape) < density)
        w[:, 0] += 1e-3
        return w / w.sum(axis=1, keepdims=True)

    faces = {
        "bone_f": rng.integers(0, N_BONE, size=(12, 3)),
        "muscle_f": rng.integers(0, N_MUSCLE, size=(9, 3)),
        "skin_f": rng.integers(0, N_SKIN, size=(15, 3)),
    }
    return {
        "all_sw": rows((N, 25)),
        "all_pbs": rng.normal(size=(N, 3, 171)) * 2.0,
        "jreg_bone": rows((25, N_BONE)),
        "jreg_mano": rows((21, N_SKIN), density=0.1),
        "shape_basis": rng.normal(size=(20, 3 * N)) * 0.05,
        "shape_pm_std": rng.uniform(20.0, 100.0, size=20),
        "shape_pm_mean": rng.normal(size=20) * 0.1,
        "vert": rng.normal(size=(N, 3)) * 50.0,
        "face": np.concatenate([
            faces["bone_f"], faces["muscle_f"] + N_BONE, faces["skin_f"] + N_BONE + N_MUSCLE
        ]),
        "pose_basis": np.linalg.qr(rng.normal(size=(57, 57)))[0],
        "pose_mean": rng.normal(size=57) * 0.2,
        "pose_pm_std": rng.uniform(0.05, 1.0, size=57),
        "pose_pm_mean": rng.normal(size=57) * 0.01,
        "bone_v_sep": N_BONE,  # plain integers, as in the file
        "skin_v_sep": -N_SKIN,
        **faces,
        "skin_v_surface_mask": np.ones(N_SKIN, dtype=np.int64),
        "skin_v_gd": rng.random((N_SKIN, N_SKIN)),
    }  # fmt: skip


def make_dummy_mano_vreg(seed: int = 0, sets: int = 20, count: int = 12) -> dict:
    """Random data in the layout of ``NIMBLE_MANO_VREG.pkl``."""
    rng = np.random.default_rng(seed)
    coords = rng.random((sets, count, 3))
    return {
        "lmk_faces_idx": rng.integers(0, 15, size=(sets, count)),
        "lmk_bary_coords": coords / coords.sum(axis=-1, keepdims=True),
    }


@pytest.fixture
def data() -> dict:
    return make_dummy_nimble_dict()


def params(seed: int = 1, batch: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "betas": rng.normal(size=(batch, 20)) * 0.5,
        "hand_pose": rng.normal(size=(batch, NUM_HAND_POSE)) * 0.4,
        "global_orient": rng.normal(size=(batch, 3)) * 0.5,
        "transl": rng.normal(size=(batch, 3)) * 0.1,
    }


def test_names_and_parents():
    assert len(JOINT_NAMES) == len(PARENTS) == 25
    assert NIMBLE.info.name == "nimble" and NIMBLE.info.url.startswith("https://")
    # Each finger is a chain from the carpal joint to its fingertip.
    assert [JOINT_NAMES[p] for p in PARENTS[1:6]] == ["carpal", "met1", "pro1", "dis1", "carpal"]


def test_template_in_metres_at_the_zero_pose(data):
    model = NIMBLE.from_dict(data)
    out = model(flat_hand_mean=True, normalized=False, mesh="all")
    np.testing.assert_allclose(out.vertices[0], data["vert"] * 1e-3, atol=1e-12)
    joints = data["jreg_bone"] @ data["vert"][:N_BONE] * 1e-3
    np.testing.assert_allclose(out.joints[0], joints, atol=1e-12)
    assert out.vertices.shape == (1, N, 3) and out.joints.shape == (1, 25, 3)
    np.testing.assert_array_equal(out.faces, data["face"])


def test_normalized_betas_are_in_standard_deviations(data):
    model = NIMBLE.from_dict(data)
    betas = np.random.default_rng(2).normal(size=(1, 20))
    raw = betas * data["shape_pm_std"] + data["shape_pm_mean"]
    a = model(betas=betas, flat_hand_mean=True, mesh="all")
    b = model(betas=raw, flat_hand_mean=True, normalized=False, mesh="all")
    np.testing.assert_allclose(a.vertices, b.vertices, atol=1e-12)
    expected = data["vert"] + (raw @ data["shape_basis"]).reshape(N, 3)
    np.testing.assert_allclose(a.vertices[0], expected * 1e-3, atol=1e-12)
    # Fewer betas: the rest are zero coefficients (not zero standard deviations).
    few = model(betas=raw[:, :5], flat_hand_mean=True, normalized=False)
    padded = np.pad(raw[:, :5], ((0, 0), (0, 15)))
    full = model(betas=padded, flat_hand_mean=True, normalized=False)
    np.testing.assert_allclose(few.vertices, full.vertices, atol=1e-12)


def test_meshes_are_the_layers_of_all_vertices(data):
    model = NIMBLE.from_dict(data)
    p = params()
    everything = model(**p, mesh="all").vertices
    parts = [model(**p, mesh=mesh) for mesh in ("bone", "muscle", "skin")]
    np.testing.assert_allclose(np.concatenate([o.vertices for o in parts], axis=1), everything)
    for out, key in zip(parts, ("bone_f", "muscle_f", "skin_f")):
        np.testing.assert_array_equal(out.faces, data[key])
    assert model.num_vertices == N_SKIN
    with pytest.raises(ValueError, match="mesh"):
        model(mesh="fat")


def test_pca_and_mean_pose(data):
    model = NIMBLE.from_dict(data)
    coefficients = np.random.default_rng(3).normal(size=(2, 30))
    pose = (coefficients * data["pose_pm_std"][:30] + data["pose_pm_mean"][:30]) @ data[
        "pose_basis"
    ][:30]
    a = model(hand_pose=coefficients, use_pca=True)
    b = model(hand_pose=pose + data["pose_mean"], flat_hand_mean=True)
    c = model(hand_pose=pose)
    np.testing.assert_allclose(a.vertices, b.vertices, atol=1e-12)
    np.testing.assert_allclose(a.vertices, c.vertices, atol=1e-12)
    np.testing.assert_allclose(a.full_pose[:, 3:], pose + data["pose_mean"], atol=1e-12)
    assert a.full_pose.shape == (2, 60)
    with pytest.raises(ValueError, match="57"):
        model(hand_pose=np.zeros((1, 30)))


def test_fingertips_do_not_rotate_and_root_turns_about_the_carpal_joint(data):
    model = NIMBLE.from_dict(data)
    p = params(batch=1)
    rest = model(betas=p["betas"], flat_hand_mean=True)
    out = model(betas=p["betas"], global_orient=p["global_orient"], flat_hand_mean=True)
    rot = axis_angle_to_matrix(p["global_orient"])[0]
    root = rest.joints[0, 0]
    np.testing.assert_allclose(out.joints[0], (rest.joints[0] - root) @ rot.T + root, atol=1e-12)
    np.testing.assert_allclose(out.vertices[0], (rest.vertices[0] - root) @ rot.T + root)


def test_left_hand_is_the_mirror_image(data):
    right, left = NIMBLE.from_dict(data), NIMBLE.from_dict(data, side="left")
    p = params()
    p["global_orient"] = p["global_orient"] * 0.0
    p["transl"] = p["transl"] * 0.0
    for mesh in ("skin", "all"):
        a, b = right(**p, mesh=mesh), left(**p, mesh=mesh)
        np.testing.assert_allclose(b.vertices, a.vertices * MIRROR, atol=1e-12)
        np.testing.assert_allclose(b.joints, a.joints * MIRROR, atol=1e-12)
        np.testing.assert_array_equal(b.faces, a.faces[:, ::-1])
    with pytest.raises(ValueError, match="side"):
        NIMBLE.from_dict(data, side="both")


def test_batch_and_translation(data):
    model = NIMBLE.from_dict(data)
    p = params(batch=3)
    out = model(**p)
    assert out.vertices.shape == (3, N_SKIN, 3)
    single = model(**{k: v[1] for k, v in p.items()})
    np.testing.assert_allclose(single.vertices[0], out.vertices[1], atol=1e-12)
    moved = model(**{**p, "transl": p["transl"] + 1.0})
    np.testing.assert_allclose(moved.vertices, out.vertices + 1.0, atol=1e-12)
    np.testing.assert_allclose(moved.joints, out.joints + 1.0, atol=1e-12)
    with pytest.raises(ValueError, match="batch"):
        model(betas=np.zeros((2, 20)), hand_pose=np.zeros((3, 57)))


def test_rotation_matrices(data):
    model = NIMBLE.from_dict(data, side="left")
    p = params()
    expected = model(**p, flat_hand_mean=True)
    out = model(
        betas=p["betas"],
        hand_pose=axis_angle_to_matrix(p["hand_pose"].reshape(2, 19, 3)),
        global_orient=axis_angle_to_matrix(p["global_orient"]),
        transl=p["transl"],
        pose_format="matrix",
    )
    np.testing.assert_allclose(out.vertices, expected.vertices, atol=1e-12)
    assert out.full_pose is None


def test_mano_joints_are_regressed_from_the_skin(data):
    model = NIMBLE.from_dict(data)
    p = params()
    out = model(**p, mano_joints=True)
    skin = model(**{**p, "transl": None}).vertices
    expected = np.einsum("jv,bvc->bjc", data["jreg_mano"], skin) + p["transl"][:, None]
    np.testing.assert_allclose(out.joints, expected, atol=1e-12)
    assert model.output_joint_names(mano_joints=True) == MANO_JOINT_NAMES
    assert model.joint_indices(["index4"], mano_joints=True) == [8]
    assert model.output_joint_names() == JOINT_NAMES


def test_mano_topology(data):
    vreg = make_dummy_mano_vreg()
    model = NIMBLE.from_dict(data, mano_data=vreg)
    skin = model(**params()).vertices
    corners = skin[:, data["skin_f"][vreg["lmk_faces_idx"]]]  # (B, sets, count, 3, 3)
    expected = np.einsum("bsvkc,svk->bsvc", corners, vreg["lmk_bary_coords"]).mean(axis=1)
    np.testing.assert_allclose(model.mano_vertices(skin), expected, atol=1e-12)
    with pytest.raises(ModelNotFoundError, match="NIMBLE_MANO_VREG"):
        NIMBLE.from_dict(data).mano_vertices(skin)


def test_loads_the_official_layout(tmp_path, data):
    (tmp_path / "nimble" / "assets").mkdir(parents=True)
    with open(tmp_path / "nimble" / "assets" / "NIMBLE_DICT_9137.pkl", "wb") as f:
        pickle.dump(data, f, protocol=4)
    model = load_model("nimble", model_dir=tmp_path)
    p = params()
    np.testing.assert_allclose(model(**p).vertices, NIMBLE.from_dict(data)(**p).vertices)
    assert model.mano_vertex_ids is None
    with open(tmp_path / "nimble" / "assets" / "NIMBLE_MANO_VREG.pkl", "wb") as f:
        pickle.dump(make_dummy_mano_vreg(), f, protocol=4)
    assert load_model("nimble", model_dir=tmp_path).mano_vertex_ids.shape == (12, 60)


def test_loads_pickled_torch_tensors(tmp_path, data):
    """The official files hold torch tensors (some of them transposed views)."""
    torch = pytest.importorskip("torch")
    tensors = {
        k: torch.tensor(v, dtype=torch.float32 if v.dtype.kind == "f" else torch.int64)
        for k, v in data.items()
        if k not in ("bone_v_sep", "skin_v_sep", "skin_v_surface_mask", "skin_v_gd")
    }
    tensors["pose_basis"] = tensors["pose_basis"].T.contiguous().T
    tensors["shape_basis"] = torch.cat([tensors["shape_basis"].T, torch.zeros(3 * N, 4)], 1).T[:20]
    with open(tmp_path / "NIMBLE_DICT_9137.pkl", "wb") as f:
        pickle.dump({**data, **tensors}, f, protocol=4)
    model = load_model("nimble", model_dir=tmp_path)
    p = params()
    expected = NIMBLE.from_dict(data)(**p).vertices
    np.testing.assert_allclose(model(**p).vertices, expected, atol=1e-6)


def test_missing_model_explains_where_to_get_it(tmp_path):
    with pytest.raises(ModelNotFoundError, match="NIMBLE_model"):
        NIMBLE(model_dir=tmp_path)


def test_real_model():
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_DICT_9137.pkl")
    model = NIMBLE(model_dir=root)
    out = model()
    assert out.vertices.shape == (1, 5990, 3) and out.faces.shape == (9984, 3)
    assert model(mesh="all").vertices.shape == (1, 14970, 3)
    # A hand in metres, fingers along +z, palm towards -y (a right hand).
    size = np.ptp(out.vertices[0], axis=0)
    assert 0.12 < size[2] < 0.25
    joints = dict(zip(JOINT_NAMES, out.joints[0]))
    normal = np.cross(joints["pro2"] - joints["carpal"], joints["pro5"] - joints["carpal"])
    assert (joints["dis1_end"] - joints["carpal"]) @ normal > 0
    # The joints regressed from the skin lie near the model's own joints.
    mano = dict(zip(MANO_JOINT_NAMES, model(mano_joints=True).joints[0]))
    for a, b in (("carpal", "wrist"), ("pro2", "index1"), ("dis3_end", "middle4")):
        assert np.linalg.norm(joints[a] - mano[b]) < 0.015
    if model.mano_vertex_ids is not None:
        assert model.mano_vertices(out.vertices).shape == (1, 778, 3)


TEX_SIDE = 4  # the texture maps of the dummy model are 4 x 4 images


def make_dummy_texture(seed: int = 0) -> dict:
    """Like ``NIMBLE_TEX_DICT.pkl``: three maps, each a PCA over the pixels (blue first)."""
    rng = np.random.default_rng(seed)
    size = TEX_SIDE * TEX_SIDE * 3
    return {
        name: {
            "img_size": TEX_SIDE,
            "basis": rng.normal(scale=0.2, size=(size, 10)).astype(np.float32),
            "mean": rng.uniform(0.2, 0.8, size=(size, 1)).astype(np.float32),
            "std": rng.uniform(0.5, 2.0, size=10).astype(np.float32),
        }
        for name in ("diffuse", "normal", "spec")
    }


def make_dummy_uv_lines(data: dict, seed: int = 0) -> list[str]:
    """Like ``NIMBLE_TEX_FUV.pkl``: the UV part of an OBJ file of the skin, as lines."""
    rng = np.random.default_rng(seed)
    faces = np.asarray(data["skin_f"])
    count = N_SKIN + 7  # more UV coordinates than vertices, as along seams
    uvs = rng.uniform(size=(count, 2))
    uv_faces = rng.integers(0, count, size=faces.shape)
    lines = ["\n", "usemtl material_0\n"]
    lines += [f"vt {u:.6f} {v:.6f}\n" for u, v in uvs[:-1]]
    lines += [
        "f " + " ".join(f"{a + 1}/{t + 1}/{a + 1}" for a, t in zip(f, uv)) + "\n"
        for f, uv in zip(faces, uv_faces)
    ]
    lines.insert(-2, f"vt {uvs[-1][0]:.6f} {uvs[-1][1]:.6f}\n")  # one comes among the faces
    return [*lines, "# End of File\n"]


def test_texture(data):
    tex = make_dummy_texture()
    model = NIMBLE.from_dict(data, texture_data=tex)
    assert model.num_texture_coefficients == 10
    rng = np.random.default_rng(0)
    alpha = rng.normal(size=(2, 10)).astype(np.float32)
    out = model.texture(alpha)
    for image, key in ((out.diffuse, "diffuse"), (out.normal, "normal"), (out.specular, "spec")):
        part = tex[key]
        raw = (alpha * part["std"]) @ part["basis"].T + part["mean"][:, 0]
        expected = np.clip(raw.reshape(2, TEX_SIDE, TEX_SIDE, 3)[..., ::-1], 0, 1)  # BGR -> RGB
        assert image.shape == (2, TEX_SIDE, TEX_SIDE, 3) and image.dtype == np.float32
        np.testing.assert_allclose(image, expected, atol=1e-6)
        assert image.min() >= 0 and image.max() <= 1
    # Fewer coefficients, one set without a batch axis, raw coefficients, the mean.
    np.testing.assert_allclose(
        model.texture(alpha[0, :4]).diffuse,
        model.texture(np.r_[alpha[0, :4], np.zeros(6, np.float32)][None]).diffuse,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        model.texture(alpha * tex["diffuse"]["std"], normalized=False).diffuse,
        out.diffuse,
        atol=1e-5,
    )
    mean = tex["normal"]["mean"].reshape(1, TEX_SIDE, TEX_SIDE, 3)[..., ::-1]
    only = model.texture(maps=("normal",))
    np.testing.assert_allclose(only.normal, mean, atol=1e-7)
    assert only.diffuse is None and only.specular is None
    with pytest.raises(ValueError, match="10 coefficients"):
        model.texture(np.zeros(11))
    with pytest.raises(ValueError, match="maps"):
        model.texture(maps=("albedo",))


def test_uv(data):
    lines = make_dummy_uv_lines(data)
    model = NIMBLE.from_dict(data, uv_lines=lines)
    assert model.uvs.shape == (N_SKIN + 7, 2)
    assert model.uv_faces.shape == model.faces.shape
    first = [
        int(c.split("/")[1]) - 1 for c in next(x for x in lines if x.startswith("f ")).split()[1:]
    ]
    assert model.uv_faces[0].tolist() == first
    # The mirrored hand: the corners of a face and their UV coordinates stay together.
    left = NIMBLE.from_dict(data, side="left", uv_lines=lines)
    np.testing.assert_array_equal(left.uv_faces, model.uv_faces[:, ::-1])
    np.testing.assert_array_equal(left.faces, model.faces[:, ::-1])
    np.testing.assert_array_equal(left.uvs, model.uvs)

    other = [
        x.replace("f ", "f 1/1/1 ", 1).rsplit(" ", 1)[0] + "\n" if x.startswith("f ") else x
        for x in lines
    ]
    with pytest.raises(ValueError, match="not those of the skin"):
        NIMBLE.from_dict(data, uv_lines=other)
    bare = NIMBLE.from_dict(data)  # no files to read them from
    with pytest.raises(ModelNotFoundError, match="NIMBLE_TEX_FUV.pkl"):
        bare.uvs  # noqa: B018
    with pytest.raises(ModelNotFoundError, match="NIMBLE_TEX_DICT.pkl"):
        bare.texture()


def test_real_texture():
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_TEX_DICT.pkl")
    real_model_dir_or_skip("nimble/assets/NIMBLE_TEX_FUV.pkl")
    model = NIMBLE(model_dir=root)
    assert model.uvs.shape == (5330, 2) and model.uv_faces.shape == (9984, 3)
    assert model.uvs.min() >= 0 and model.uvs.max() <= 1
    mean = model.texture(maps=("diffuse",)).diffuse
    assert mean.shape == (1, 1024, 1024, 3)
    red, green, blue = mean.reshape(-1, 3).mean(axis=0)
    assert red > green > blue  # skin, in RGB
    # The official demo draws the coefficients from [-0.5, 0.5]: much more saturates the image.
    varied = model.texture(np.r_[0.4, -0.3], maps=("diffuse",)).diffuse
    assert 0.02 < np.abs(varied - mean).mean() < 0.3
    assert ((varied > 0) & (varied < 1)).mean() > 0.99


CUBE = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], dtype=np.float64)
CUBE_FACES = np.array(
    [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
     [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
)  # fmt: skip


def test_rays_cross_a_cube():
    from hand2hand.models.nimble import _ray_hits

    origins = np.array([[0.3, 0.4, 0.5], [0.3, 0.4, -1.0], [0.3, 0.4, 2.0], [5.0, 0.4, 0.5]])
    directions = np.tile([0.0, 0.0, 1.0], (4, 1))
    ray, distance = _ray_hits(origins, directions, CUBE[CUBE_FACES], chunk=20)  # several chunks
    hits = {r: sorted(distance[ray == r].round(9)) for r in range(4)}
    assert hits == {0: [0.5], 1: [1.0, 2.0], 2: [], 3: []}  # inside, through, behind, beside

    # Rays that all miss
    ray, distance = _ray_hits(origins[2:], directions[2:], CUBE[CUBE_FACES])
    assert ray.shape == distance.shape == (0,)


def test_collision_moves_the_skin_out_of_the_muscles(data):
    """A flat patch of skin, facing +z, that passes through a block of muscle."""
    import scipy.sparse

    from hand2hand.models.nimble import COLLISION_HARD, COLLISION_MARGIN

    model = NIMBLE.from_dict(data)
    size = 0.02  # a block of 2 cm
    muscle = (CUBE * size)[None]
    n = 10  # no vertex on a side of the block
    xs = np.linspace(-0.0125, 0.0325, n)
    grid = np.array([[x, y, 0.012] for x in xs for y in xs])
    quads = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1)
             for i in range(n - 1) for j in range(n - 1)]  # fmt: skip
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    model.mesh_faces = {"skin": faces, "muscle": CUBE_FACES}
    model.skin_surface = np.ones(len(grid), dtype=bool)
    # Each vertex carries its neighbour to the right by half its own move.
    spread = scipy.sparse.csr_matrix(
        (np.full(len(grid) - n, 0.5), (np.arange(n, len(grid)), np.arange(len(grid) - n))),
        shape=(len(grid), len(grid)),
    )
    model.skin_spread = spread

    out = model.push_skin_out(grid[None], muscle)[0]
    inside = np.all((grid[:, :2] > 0) & (grid[:, :2] < size), axis=1)
    assert inside.sum() == 16
    move = np.where(inside, size - 0.012 + COLLISION_MARGIN, 0.0)  # to above the block
    expected = COLLISION_HARD * move + (1 - COLLISION_HARD) * (spread @ move)
    np.testing.assert_allclose(out[:, 2] - grid[:, 2], expected, atol=1e-12)
    np.testing.assert_allclose(out[:, :2], grid[:, :2], atol=1e-12)

    # A single vertex inside is left alone, as in the official code.
    one = np.array(grid)
    one[~inside] += [0.0, 0.0, 1.0]
    one[np.nonzero(inside)[0][1:]] += [0.0, 0.0, 1.0]
    np.testing.assert_array_equal(model.push_skin_out(one[None], muscle)[0], one)


def test_collision_in_forward(data):
    model = NIMBLE.from_dict(data)
    p = params()
    skin = model(**p, handle_collision=True)
    everything = model(**p, mesh="all", handle_collision=True)
    np.testing.assert_allclose(everything.vertices[:, -N_SKIN:], skin.vertices, atol=1e-12)
    plain = model(**p, mesh="all")
    np.testing.assert_array_equal(everything.vertices[:, :-N_SKIN], plain.vertices[:, :-N_SKIN])
    np.testing.assert_array_equal(skin.joints, model(**p).joints)
    for mesh in ("bone", "muscle"):  # nothing to do
        a, b = model(**p, mesh=mesh, handle_collision=True), model(**p, mesh=mesh)
        np.testing.assert_array_equal(a.vertices, b.vertices)
    without = NIMBLE.from_dict({k: v for k, v in data.items() if k != "skin_v_gd"})
    assert without(**p).vertices.shape == skin.vertices.shape
    with pytest.raises(ValueError, match="skin_v_gd"):
        without(**p, handle_collision=True)


def test_collision_with_torch(data):
    torch = pytest.importorskip("torch")
    model = NIMBLE.from_dict(data)
    p = params()
    expected = model(**p, handle_collision=True).vertices
    tensors = {k: torch.tensor(v, requires_grad=True) for k, v in p.items()}
    out = model.to("torch", dtype=torch.float64)(**tensors, handle_collision=True)
    np.testing.assert_allclose(out.vertices.detach().numpy(), expected, atol=1e-10)
    out.vertices.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in tensors.values())


def test_real_collision():
    root = real_model_dir_or_skip("nimble/assets/NIMBLE_DICT_9137.pkl")
    model = NIMBLE(model_dir=root)
    assert model.skin_spread.nnz > 1_000_000
    # At the template nothing collides; far from the mean pose the skin enters the muscles.
    rest = {"flat_hand_mean": True}
    np.testing.assert_array_equal(
        model(**rest, handle_collision=True).vertices, model(**rest).vertices
    )
    wide = {"hand_pose": np.r_[1.5, -1.8, 1.2, np.full(9, -1.0)], "use_pca": True}
    plain, pushed = model(**wide).vertices[0], model(**wide, handle_collision=True).vertices[0]
    moved = np.linalg.norm(pushed - plain, axis=1)
    assert 10 < (moved > 1e-6).sum() < len(moved) and moved.max() < 0.03
    assert (moved[~model.skin_surface] == 0).all()  # the inside of the skin stays
    left = NIMBLE(side="left", model_dir=root)(**wide, handle_collision=True).vertices[0]
    np.testing.assert_allclose(left, pushed * MIRROR, atol=1e-9)
