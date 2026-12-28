from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hand2hand.conversion import Camera, convert, evaluate
from hand2hand.conversion import metrics as M
from hand2hand.models.mano import MANO
from tests.conftest import real_model_dir_or_skip
from tests.models.test_mano import make_dummy_mano_dict


def _sphere(radius: float, rings: int = 40, segments: int = 80):
    polar = np.linspace(0, np.pi, rings)
    azimuth = np.linspace(0, 2 * np.pi, segments, endpoint=False)
    p, a = np.meshgrid(polar, azimuth, indexing="ij")
    vertices = radius * np.stack((np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)), -1)
    i, j = np.meshgrid(np.arange(rings - 1), np.arange(segments), indexing="ij")
    a00, a01 = i * segments + j, i * segments + (j + 1) % segments
    a10, a11 = a00 + segments, a01 + segments
    faces = np.concatenate((np.stack((a00, a10, a01), -1), np.stack((a01, a10, a11), -1)))
    return vertices.reshape(-1, 3), faces.reshape(-1, 3)


def test_camera_look_at_and_projection():
    camera = Camera.look_at(eye=(0, 0, 2), target=(0, 0, 0), up=(0, 1, 0), focal=500)
    pixels, depth = camera.project(np.array([[0.0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]))
    np.testing.assert_allclose(depth, 2.0)
    np.testing.assert_allclose(pixels[0], (320, 240))
    # Looking down -z with y up: world +x is to the right of the image, +y is up (smaller v).
    np.testing.assert_allclose(pixels[1], (320 + 25, 240))
    np.testing.assert_allclose(pixels[2], (320, 240 - 25))


def test_similarity_align_recovers_the_reference():
    rng = np.random.default_rng(0)
    reference = rng.normal(size=(21, 3))
    moved = 1.7 * reference @ Rotation.random(random_state=0).as_matrix().T + (1.0, 2.0, 3.0)
    np.testing.assert_allclose(M._similarity_align(moved, reference), reference, atol=1e-10)


def test_voxel_volume_of_a_sphere_and_of_an_open_one():
    vertices, faces = _sphere(0.05)
    origin, shape = np.full(3, -0.06123), (62, 62, 62)
    exact = 4 / 3 * np.pi * 0.05**3
    volume = M._voxelize(vertices, faces, origin, 0.002, shape).sum() * 0.002**3
    assert abs(volume / exact - 1) < 0.03
    # Cutting the cap off leaves a hole, which is closed before filling.
    opened = faces[(vertices[faces][..., 2] < 0.04).all(axis=1)]
    closed_vertices, closed_faces = M._close_mesh(vertices, opened)
    assert len(closed_vertices) > len(vertices) and len(closed_faces) > len(opened)
    cut = M._voxelize(vertices, opened, origin, 0.002, shape).sum() * 0.002**3
    assert 0.9 * exact < cut < exact
    # The same result with the rays along another axis.
    turned = M._voxelize(vertices[:, [1, 2, 0]], faces, origin, 0.002, shape)
    assert turned.sum() * 0.002**3 == pytest.approx(volume, rel=0.01)


def test_volume_iou_and_silhouette_of_shifted_spheres():
    vertices, faces = _sphere(0.05)
    shifted = vertices + (0.0, 0.0, 0.05)
    below, axis = np.array([0.0, 0, -1]), np.array([0.0, 0, 1])
    vol_a, vol_b, iou = M._volumes(vertices, faces, shifted, faces, 0.002, (below, axis))
    assert vol_a == pytest.approx(vol_b, rel=0.02)
    # Two spheres of radius r at distance r share 5/16 of a sphere: IoU = (5/16) / (27/16).
    assert iou == pytest.approx(5 / 27, abs=0.01)
    # Cut at the plane z = 0: half of the first sphere, and the second one almost whole.
    vol_a, vol_b, _ = M._volumes(vertices, faces, shifted, faces, 0.002, (np.zeros(3), axis))
    assert vol_a == pytest.approx(0.5 * 4 / 3 * np.pi * 0.05**3, rel=0.05)

    camera = Camera.look_at(eye=(0, 0, 1), target=(0, 0, 0))
    assert M._silhouette_iou(camera, vertices, faces, vertices, faces) == 1.0
    side = M._silhouette_iou(camera, vertices, faces, vertices + (0.05, 0, 0), faces)
    assert 0.2 < side < 0.5  # two discs of radius r at distance r: IoU = 0.24 / ... ~ 0.24-0.3


def test_evaluate_identical_dummy_hands_has_no_joint_error():
    mano = MANO.from_dict(make_dummy_mano_dict())
    params = {"hand_pose": np.full(45, 0.1), "global_orient": [0.2, 0.1, 0.0]}
    result = evaluate(params, params, src=mano, dst=mano)
    assert result.joint_errors.shape == (1, 21)
    np.testing.assert_allclose(result.mpjpe, 0.0, atol=1e-12)
    np.testing.assert_allclose(result.reprojection_error, 0.0, atol=1e-9)
    assert set(result.summary()) >= {"mpjpe", "surface_distance", "volume_iou", "silhouette_iou"}


def test_real_evaluation():
    root = real_model_dir_or_skip("mano_v1_2/models/MANO_RIGHT.pkl")
    real_model_dir_or_skip("mhr/assets/rig.npz")
    params = {"betas": [1.0, -1.0], "hand_pose": [1.0, 0.5, -0.5], "use_pca": True}
    same = evaluate(params, params, src="mano", dst="mano", model_dir=root)
    np.testing.assert_allclose(same.surface_distance, 0.0, atol=1e-12)
    np.testing.assert_allclose(same.volume_iou, 1.0)
    np.testing.assert_allclose(same.silhouette_iou, 1.0)
    assert 1e-4 < same.volume_source[0] < 6e-4  # a hand is a few hundred millilitres

    converted = convert(params, src="mano", dst="mhr", model_dir=root)
    result = converted.evaluate()
    np.testing.assert_allclose(result.joint_errors, converted.errors)
    # The alignment minimises the squares of the errors, so it bounds the root mean square.
    assert result.mpjpe_procrustes[0] <= np.sqrt(np.mean(result.joint_errors[0] ** 2)) + 1e-9
    assert 0.4 < result.volume_iou[0] < 1.0
    assert 0.6 < result.silhouette_iou[0] < 1.0
    assert result.reprojection_error[0] < 5.0
    assert "MPJPE" in str(result)
