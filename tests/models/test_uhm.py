from __future__ import annotations

import pickle

import numpy as np
import pytest

from hand2hand.geometry import axis_angle_to_matrix
from hand2hand.models.uhm import (
    _NEIGHBOUR_FLAGS,
    _NEIGHBOURS,
    ID_CODE_DIM,
    JOINT_NAMES,
    NUM_HAND_POSE,
    PARENTS,
    UHM,
)
from hand2hand.paths import ModelNotFoundError
from tests.conftest import real_model_dir_or_skip

MIRROR = np.array([-1.0, 1.0, 1.0])
N, J, HIDDEN = 30, 24, 256
# The official names of the joints and of the bone offsets that the identity sets.
OFFICIAL_JOINTS = (
    "Wrist Thumb_0 Thumb_1 Thumb_2 Thumb_3 Thumb_4 Index_1 Index_2 Index_3 Index_4 "
    "Middle_1 Middle_2 Middle_3 Middle_4 Ring_1 Ring_2 Ring_3 Ring_4 "
    "Pinky_0 Pinky_1 Pinky_2 Pinky_3 Pinky_4 Forearm"
).split()
OFFICIAL_BONES = [
    f"{finger}_{k}_{axis}"
    for k, axis in ((1, "X"), (1, "Z"), (2, "X"), (3, "X"), (4, "X"))
    for finger in ("Index", "Middle", "Ring", "Pinky", "Thumb")
]


def _rotation(rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def make_dummy_uhm(seed: int = 0) -> tuple[dict, dict]:
    """Random data in the layout of the UHM files (no real data)."""
    rng = np.random.default_rng(seed)
    local = np.tile(np.eye(4), (J, 1, 1))
    world = np.tile(np.eye(4), (J, 1, 1))
    for j in range(1, J):
        local[j, :3, :3] = _rotation(rng)
        local[j, :3, 3] = rng.normal(size=3) * 30.0  # millimetres
        world[j] = world[PARENTS[j]] @ local[j]
    weights = rng.random((N, J)) * (rng.random((N, J)) < 0.3)
    weights[:, 0] += 1e-3
    weights[-4:, :-1] = 0.0  # a few vertices of the forearm alone
    weights[-4:, -1] = 1.0
    template = {
        "vertices": rng.normal(size=(N, 3)) * 5.0,  # centimetres
        "faces": rng.integers(0, N, size=(16, 3)),
        "local_pose": local.astype(np.float32),
        "global_pose": world.astype(np.float32),
        "skinning_weight": (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32),
    }
    f4 = lambda shape, scale: (rng.normal(size=shape) * scale).astype(np.float32)  # noqa: E731
    state = {
        "id_decoder.scale.0.weight": f4((HIDDEN, 32), 0.1),
        "id_decoder.scale.0.bias": f4((HIDDEN,), 0.1),
        "id_decoder.scale.2.weight": f4((26, HIDDEN), 0.02),
        "id_decoder.scale.2.bias": f4((26,), 0.02),
        "id_decoder.vertex.0.weight": f4((HIDDEN, 32), 0.1),
        "id_decoder.vertex.0.bias": f4((HIDDEN,), 0.1),
        "id_decoder.vertex.2.weight": f4((3 * N, HIDDEN), 0.3),
        "id_decoder.vertex.2.bias": f4((3 * N,), 0.3),
        "pose_decoder.vertex.0.weight": f4((23 * HIDDEN, 50, 1), 0.2),
        "pose_decoder.vertex.0.bias": f4((23 * HIDDEN,), 0.2),
        "pose_decoder.vertex.2.weight": f4((23 * 3 * N, HIDDEN, 1), 0.5),
        "pose_decoder.vertex.2.bias": f4((23 * 3 * N,), 0.5),
        "pose_decoder.mask": f4((23, N), 1.0),  # about half of it is below zero
        "handposer_decoder.decoder.0.weight": f4((128, 32), 0.2),
        "handposer_decoder.decoder.0.bias": f4((128,), 0.2),
        "handposer_decoder.decoder.2.weight": f4((128, 128), 0.1),
        "handposer_decoder.decoder.2.bias": f4((128,), 0.1),
        "handposer_decoder.decoder.4.weight": f4((138, 128), 0.1),
        "handposer_decoder.decoder.4.bias": f4((138,), 0.1),
    }
    return template, state


def params(seed: int = 1, batch: int = 2) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "id_code": rng.normal(size=(batch, ID_CODE_DIM)),
        "hand_pose": rng.normal(size=(batch, NUM_HAND_POSE)) * 0.3,
        "global_orient": rng.normal(size=(batch, 3)) * 0.5,
        "transl": rng.normal(size=(batch, 3)) * 0.1,
    }


@pytest.fixture
def data() -> tuple[dict, dict]:
    return make_dummy_uhm()


def reference(template: dict, state: dict, p: dict) -> tuple[np.ndarray, np.ndarray]:
    """The forward pass of one sample after another, written out step by step with the
    official names, 4x4 matrices and the units of the description of the model."""
    w = {k: np.asarray(v, dtype=np.float64) for k, v in state.items()}
    relu = lambda x: np.maximum(x, 0.0)  # noqa: E731
    all_vertices, all_joints = [], []
    for b in range(p["id_code"].shape[0]):
        code = p["id_code"][b]
        rot = axis_angle_to_matrix(p["hand_pose"][b].reshape(23, 3))
        root = axis_angle_to_matrix(p["global_orient"][b])

        out = w["id_decoder.scale.2.weight"] @ relu(
            w["id_decoder.scale.0.weight"] @ code + w["id_decoder.scale.0.bias"]
        )
        out = out + w["id_decoder.scale.2.bias"]
        scale = 2.0 ** out[0]
        bones = np.zeros((J, 3))
        for j, name in enumerate(OFFICIAL_JOINTS):
            for a, axis in enumerate("XYZ"):
                if f"{name}_{axis}" in OFFICIAL_BONES:
                    bones[j, a] = out[1 + OFFICIAL_BONES.index(f"{name}_{axis}")] / 100.0
        shape = w["id_decoder.vertex.2.weight"] @ relu(
            w["id_decoder.vertex.0.weight"] @ code + w["id_decoder.vertex.0.bias"]
        )
        shape = (shape + w["id_decoder.vertex.2.bias"]).reshape(N, 3) / 1000.0

        def six(r):  # the first two rows; the fingertips count as not rotated
            return np.stack(
                [
                    np.concatenate([np.eye(3)[0], np.eye(3)[1]])
                    if OFFICIAL_JOINTS[j + 1].endswith("4")
                    else np.concatenate([r[j, 0], r[j, 1]])
                    for j in range(23)
                ]
            )

        def per_joint(pose6, code=code):  # (23, N, 3): the grouped network, one joint at a time
            pose6 = pose6 - np.array([1.0, 0, 0, 0, 1, 0])
            w0 = w["pose_decoder.vertex.0.weight"].reshape(23, HIDDEN, 50)
            b0 = w["pose_decoder.vertex.0.bias"].reshape(23, HIDDEN)
            w2 = w["pose_decoder.vertex.2.weight"].reshape(23, 3 * N, HIDDEN)
            b2 = w["pose_decoder.vertex.2.bias"].reshape(23, 3 * N)
            result = []
            for j in range(23):
                near = [pose6[n] * flag for n, flag in zip(_NEIGHBOURS[j], _NEIGHBOUR_FLAGS[j])]
                x = np.concatenate([*near, code])
                result.append((w2[j] @ relu(w0[j] @ x + b0[j]) + b2[j]).reshape(N, 3) / 1000.0)
            return np.stack(result)

        delta = per_joint(six(rot)) - per_joint(six(np.tile(np.eye(3), (23, 1, 1))))
        posed = (relu(w["pose_decoder.mask"])[:, :, None] * delta).sum(axis=0)

        local = np.asarray(template["local_pose"], dtype=np.float64).copy()
        rest = np.asarray(template["global_pose"], dtype=np.float64).copy()
        local[:, :3, 3] = (local[:, :3, 3] / 1000.0 + bones) * scale
        rest[:, :3, 3] /= 1000.0
        scaled_rest = rest.copy()
        scaled_rest[:, :3, 3] *= scale
        pose = np.tile(np.eye(4), (J, 1, 1))
        pose[0, :3, :3] = root
        pose[1:, :3, :3] = rot
        world = [pose[0] @ rest[0]]
        for j in range(1, J):
            world.append(world[PARENTS[j]] @ local[j] @ pose[j])
        world = np.stack(world)
        skin = world @ np.linalg.inv(scaled_rest)
        mesh = (np.asarray(template["vertices"], dtype=np.float64) / 100.0 + shape + posed) * scale
        mesh1 = np.concatenate([mesh, np.ones((N, 1))], axis=1)
        sw = np.asarray(template["skinning_weight"], dtype=np.float64)
        vertices = np.einsum("vj,jrc,vc->vr", sw, skin[:, :3], mesh1)
        all_vertices.append(vertices + p["transl"][b])
        all_joints.append(world[:, :3, 3] + p["transl"][b])
    return np.stack(all_vertices), np.stack(all_joints)


def test_forward_matches_the_written_out_computation(data):
    model = UHM.from_dict(*data)
    p = params()
    out = model(**p)
    vertices, joints = reference(*data, p)
    assert out.vertices.shape == (2, N, 3) and out.joints.shape == (2, J, 3)
    np.testing.assert_allclose(out.vertices, vertices, atol=1e-7)  # float32 pose offsets
    np.testing.assert_allclose(out.joints, joints, atol=1e-9)
    assert out.full_pose.shape == (2, 72)
    assert len(JOINT_NAMES) == J and model.num_betas == 32


def test_rest_pose_has_no_pose_offsets(data):
    model = UHM.from_dict(*data)
    code = params()["id_code"]
    with_offsets = model(id_code=code)
    without = model(id_code=code, apply_correctives=False)
    np.testing.assert_allclose(with_offsets.vertices, without.vertices, atol=1e-12)
    # The rotations of the fingertips and of the forearm move no pose offsets.
    pose = np.zeros((1, 23, 3))
    for name in ("thumb4", "index4", "pinky4"):
        pose[0, JOINT_NAMES.index(name) - 1] = [0.3, -0.2, 0.1]
    rot = axis_angle_to_matrix(pose)
    offsets = model.pose_offsets(code[:1], rot)
    np.testing.assert_allclose(offsets, 0.0, atol=1e-12)
    pose[0, JOINT_NAMES.index("index2") - 1] = [0.0, 0.0, 0.5]
    assert np.abs(model.pose_offsets(code[:1], axis_angle_to_matrix(pose))).max() > 1e-6


def test_without_pose_correctives(data):
    template, state = data
    full = UHM.from_dict(template, state)
    small = {k: v for k, v in state.items() if not k.startswith("pose_decoder.")}
    light = UHM.from_dict(template, small, pose_correctives=False)
    p = params()
    np.testing.assert_allclose(
        light(**p).vertices, full(**p, apply_correctives=False).vertices, atol=1e-12
    )


def test_left_is_the_mirror_image(data):
    right, left = UHM.from_dict(*data), UHM.from_dict(*data, side="left")
    p = params()
    mirrored = dict(p)
    rot = axis_angle_to_matrix(p["global_orient"])
    mirrored["global_orient"] = rot * np.outer(MIRROR, MIRROR)
    mirrored["hand_pose"] = axis_angle_to_matrix(p["hand_pose"].reshape(2, 23, 3))
    mirrored["transl"] = p["transl"] * MIRROR
    a = left(
        **{**p, "global_orient": rot, "hand_pose": mirrored["hand_pose"]}, pose_format="matrix"
    )
    b = right(**mirrored, pose_format="matrix")
    np.testing.assert_allclose(a.vertices, b.vertices * MIRROR, atol=1e-7)
    np.testing.assert_allclose(a.joints, b.joints * MIRROR, atol=1e-12)
    np.testing.assert_array_equal(left.faces, right.faces[:, ::-1])


def test_pose_formats_and_batches(data):
    model = UHM.from_dict(*data)
    p = params()
    rot = {
        "hand_pose": axis_angle_to_matrix(p["hand_pose"].reshape(2, 23, 3)),
        "global_orient": axis_angle_to_matrix(p["global_orient"]),
    }
    out = model(**{**p, **rot}, pose_format="matrix")
    np.testing.assert_allclose(out.vertices, model(**p).vertices, atol=1e-7)
    assert out.full_pose is None
    single = model(id_code=p["id_code"][0], hand_pose=p["hand_pose"][0])
    both = model(id_code=p["id_code"], hand_pose=p["hand_pose"][0])
    np.testing.assert_allclose(single.vertices[0], both.vertices[0], atol=1e-7)
    assert model().vertices.shape == (1, N, 3)
    with pytest.raises(ValueError):
        model(id_code=np.zeros(10))
    with pytest.raises(ValueError):
        model(hand_pose=np.zeros(45))


def test_pose_code_gives_rotations(data):
    model = UHM.from_dict(*data)
    rot = model.decode_pose_code(np.random.default_rng(3).normal(size=(2, 32)))
    assert rot.shape == (2, 23, 3, 3)
    np.testing.assert_allclose(
        rot @ np.swapaxes(rot, -1, -2), np.tile(np.eye(3), (2, 23, 1, 1)), atol=1e-12
    )
    np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)
    # The six values of the network are the first two rows, made orthonormal.
    w = {k: np.asarray(v, dtype=np.float64) for k, v in data[1].items() if "handposer" in k}
    x = np.random.default_rng(3).normal(size=(2, 32))[0]
    for layer in (0, 2):
        key = f"handposer_decoder.decoder.{layer}"
        x = np.maximum(w[f"{key}.weight"] @ x + w[f"{key}.bias"], 0.0)
    six = (w["handposer_decoder.decoder.4.weight"] @ x + w["handposer_decoder.decoder.4.bias"])[:6]
    np.testing.assert_allclose(rot[0, 0, 0], six[:3] / np.linalg.norm(six[:3]), atol=1e-12)
    assert model(hand_pose=rot, pose_format="matrix").vertices.shape == (2, N, 3)


def test_rejects_weights_of_another_size(data):
    template, state = data
    wrong = dict(state)
    wrong["pose_decoder.mask"] = np.zeros((23, N + 1), dtype=np.float32)
    with pytest.raises(ValueError, match="pose_decoder.mask"):
        UHM.from_dict(template, wrong)
    missing = {k: v for k, v in state.items() if k != "id_decoder.scale.0.bias"}
    with pytest.raises(ValueError, match="id_decoder.scale.0.bias"):
        UHM.from_dict(template, missing)


def write_uhm_template(path, template) -> None:
    """The template files of UHM, as the official repository holds them."""
    lines = [f"v {x} {y} {z}" for x, y, z in template["vertices"]]
    lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in template["faces"]]
    (path / "template.obj").write_text("\n".join(lines) + "\n")
    rig = {k: template[k] for k in ("local_pose", "global_pose", "skinning_weight")}
    with open(path / "template.pkl", "wb") as f:
        pickle.dump(rig, f)


def test_loads_the_official_layout(tmp_path, data):
    torch = pytest.importorskip("torch")
    template, state = data
    folder = tmp_path / "UHM" / "UHM"
    folder.mkdir(parents=True)
    write_uhm_template(folder, template)
    torch.save({k: torch.from_numpy(v) for k, v in state.items()}, folder / "ckpt.pth")
    model = UHM(model_dir=tmp_path)
    assert not isinstance(model._pose_w2, np.memmap)
    p = params()
    np.testing.assert_allclose(model(**p).vertices, UHM.from_dict(*data)(**p).vertices, atol=1e-7)


def test_large_weights_stay_on_disk(tmp_path, data, monkeypatch):
    torch = pytest.importorskip("torch")
    template, state = data
    write_uhm_template(tmp_path, template)
    torch.save({k: torch.from_numpy(v) for k, v in state.items()}, tmp_path / "ckpt.pth")
    monkeypatch.setattr("hand2hand.models.uhm._MMAP_MIN_BYTES", 1 << 16)
    model = UHM(model_dir=tmp_path)
    assert isinstance(model._pose_w2, np.memmap)
    p = params()
    expected = UHM.from_dict(*data)(**p)
    np.testing.assert_allclose(model(**p).vertices, expected.vertices, atol=1e-7)
    twin = model.to("torch", dtype=torch.float64)
    assert twin._pose_w2.dtype == torch.float32
    out = twin(**{k: torch.tensor(v) for k, v in p.items()})
    np.testing.assert_allclose(out.vertices.numpy(), expected.vertices, atol=1e-7)


def test_explains_a_missing_or_moved_weights_file(tmp_path, data):
    write_uhm_template(tmp_path, data[0])
    with pytest.raises(ModelNotFoundError, match="ckpt.pth"):
        UHM(model_dir=tmp_path)
    (tmp_path / "ckpt.pth").write_bytes(b"%PDF-1.7\nThis file has been moved.")
    with pytest.raises(ModelNotFoundError, match="PDF"):
        UHM(model_dir=tmp_path)


def test_real_model():
    model_dir = real_model_dir_or_skip("uhm/ckpt.pth")
    with open(model_dir / "uhm" / "ckpt.pth", "rb") as f:
        if f.read(4) == b"%PDF":
            pytest.skip("ckpt.pth is the notice that the file has moved")
    model = UHM(model_dir=model_dir)
    assert model.num_vertices == 15930
    out = model(**params())
    assert out.vertices.shape == (2, 15930, 3) and np.isfinite(out.vertices).all()
    # A hand: about 20 cm from the wrist to the tip of the middle finger.
    rest = model()
    reach = np.linalg.norm(rest.joints[0, JOINT_NAMES.index("middle4")] - rest.joints[0, 0])
    assert 0.12 < reach < 0.25
