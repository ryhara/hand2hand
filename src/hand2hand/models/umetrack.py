"""UmeTrack generic hand model (Han et al., "UmeTrack", SIGGRAPH Asia 2022).

Official repository: https://github.com/facebookresearch/UmeTrack

The model is the file ``dataset/generic_hand_model.json`` of the official repository
(CC BY-NC 4.0). It is not distributed with hand2hand.

The hand has 20 single-axis finger joints (four per finger) and is skinned to 17
frames: the root and the wrist (both follow the wrist transform), then three frames
per finger. Each joint rotates about its own axis through its rest position, with all
positions and axes given in the rest pose of the hand, so the frame of a joint is the
product of the wrist transform and the rotations of the joints from the base of its
finger to itself. Joints without a frame (the first joint of each finger) only affect
their children. The two wrist joints listed in the file are not used: the wrist pose is
the global transform.

The file holds a left hand in millimetres. The right hand is its mirror image (x is
negated); joint angles keep their meaning. Outputs are in metres.

Usage::

    umetrack = hand2hand.load_model("umetrack", side="right")
    out = umetrack(joint_angles=np.zeros(20), hand_scale=1.0)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hand2hand.backend import backend_of
from hand2hand.geometry import axis_angle_to_matrix, make_transform
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import PathLike, find_model_file

INFO = ModelInfo(
    name="umetrack",
    display_name="UmeTrack",
    url="https://github.com/facebookresearch/UmeTrack",
    license="CC BY-NC 4.0 (non-commercial), (c) Meta Platforms, Inc.",
    redistributable=True,
)

FILENAME = "generic_hand_model.json"
MM_TO_M = 1e-3
NUM_FINGER_JOINTS = 20
NUM_FRAMES = 17
NO_INDEX = 255  # "none" in the file's index arrays

# The 21 landmarks of the model, in the order of the file.
JOINT_NAMES = (
    "thumb_tip", "index_tip", "middle_tip", "ring_tip", "pinky_tip",
    "wrist",
    "thumb_intermediate", "thumb_distal",
    "index_proximal", "index_intermediate", "index_distal",
    "middle_proximal", "middle_intermediate", "middle_distal",
    "ring_proximal", "ring_intermediate", "ring_distal",
    "pinky_proximal", "pinky_intermediate", "pinky_distal",
    "palm_center",
)  # fmt: skip

# Skeleton over the landmarks (for drawing): parent landmark of each landmark.
LANDMARK_PARENTS = (7, 10, 13, 16, 19, -1, 5, 6, 5, 8, 9, 5, 11, 12, 5, 14, 15, 5, 17, 18, 5)

# Names of the 20 finger joints (four per finger, from the base).
FINGER_JOINT_NAMES = tuple(
    f"{finger}{k}" for finger in ("thumb", "index", "middle", "ring", "pinky") for k in range(4)
)


def _rows(x, size: int | None, like, default: float = 0.0):
    """``x`` as a ``(B, N)`` array of the type of ``like`` (``default`` if None)."""
    xp = backend_of(like)
    if x is None:
        return xp.zeros((1, size or 1), like=like) + default
    x = xp.asarray(x, like=like)
    if size is None:  # one value per batch element
        return x.reshape(-1, 1)
    return x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])


def _expand(x, batch: int):
    if x.shape[0] not in (1, batch):
        raise ValueError(f"Inconsistent batch sizes: {x.shape[0]} vs {batch}")
    return backend_of(x).broadcast_to(x, (batch, *x.shape[1:]))


def _dense_weights(indices: np.ndarray, weights: np.ndarray, n_frames: int) -> np.ndarray:
    dense = np.zeros((indices.shape[0], n_frames))
    for k in range(indices.shape[1]):
        np.add.at(dense, (np.arange(indices.shape[0]), indices[:, k]), weights[:, k])
    return dense


class UmeTrack(HandModel):
    """UmeTrack's generic hand.

    Args:
        side: ``"right"`` or ``"left"``.
        model_dir: ``generic_hand_model.json``, a directory containing it, or the model
            root. Defaults to ``$HAND2HAND_MODEL_DIR`` or ``./models``. The official
            repository (``UmeTrack/dataset/generic_hand_model.json``) can be used as
            cloned.
    """

    info = INFO
    joint_names = JOINT_NAMES

    def __init__(self, side: str = "right", model_dir: PathLike | None = None) -> None:
        path = find_model_file(
            FILENAME,
            candidates=("umetrack", "umetrack/dataset", "UmeTrack/dataset", "dataset"),
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=f"{INFO.url} (dataset/{FILENAME})",
        )
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        self.path = Path(path)
        self._init_from_dict(data, side)

    @classmethod
    def from_dict(cls, data: dict, side: str = "right") -> UmeTrack:
        """Build from the contents of ``generic_hand_model.json`` (e.g. for tests)."""
        obj = cls.__new__(cls)
        obj.path = None
        obj._init_from_dict(data, side)
        return obj

    def _init_from_dict(self, data: dict, side: str) -> None:
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', got {side!r}")
        self.side = side
        n = NUM_FINGER_JOINTS
        axes = np.asarray(data["joint_rotation_axes"], dtype=np.float64)[:n]
        positions = np.asarray(data["joint_rest_positions"], dtype=np.float64)[:n] * MM_TO_M
        landmarks = np.asarray(data["landmark_rest_positions"], dtype=np.float64) * MM_TO_M
        vertices = np.asarray(data["mesh_vertices"], dtype=np.float64) * MM_TO_M
        faces = np.asarray(data["mesh_triangles"], dtype=np.int64)
        if side == "right":
            # Mirror x. Rotation axes are pseudo-vectors: (x, y, z) -> (x, -y, -z).
            mirror = np.array([-1.0, 1.0, 1.0])
            positions, landmarks = positions * mirror, landmarks * mirror
            vertices = vertices * mirror
            axes = axes * -mirror
            faces = faces[:, ::-1]
        self.rotation_axes = axes
        self.rest_joints = positions
        self.rest_landmarks = landmarks
        self.v_template = vertices
        self.faces = np.ascontiguousarray(faces)

        parents = np.asarray(data["joint_parent"], dtype=np.int64)[:n]
        frames = np.asarray(data["joint_frame_index"], dtype=np.int64)[:n]
        self.parents = np.where(parents == NO_INDEX, -1, parents)
        self.joint_frames = np.where(frames == NO_INDEX, -1, frames)
        if np.any(self.parents >= np.arange(n)):
            raise ValueError("Finger joints must be listed after their parents")
        self.joint_limits = np.asarray(data["joint_limits"], dtype=np.float64)[:n]
        self.weights = np.asarray(data["dense_bone_weights"], dtype=np.float64)
        self.landmark_weights = _dense_weights(
            np.asarray(data["landmark_rest_bone_indices"], dtype=np.int64),
            np.asarray(data["landmark_rest_bone_weights"], dtype=np.float64),
            NUM_FRAMES,
        )
        self.hand_scale = float(np.asarray(data.get("hand_scale", 1.0)))

    @property
    def num_vertices(self) -> int:
        return self.v_template.shape[0]

    def frame_transforms(
        self,
        joint_angles: np.ndarray,
        wrist: np.ndarray,
        scale: np.ndarray,
    ) -> np.ndarray:
        """``(B, 17, 4, 4)`` skinning transforms of the frames, for rest points scaled by ``scale``.

        Args:
            joint_angles: ``(B, 20)`` finger joint angles in radians.
            wrist: ``(B, 4, 4)`` wrist transform (metres).
            scale: ``(B,)`` hand scale.
        """
        xp = backend_of(self.rest_joints)
        rot = axis_angle_to_matrix(self.rotation_axes * joint_angles[..., None])  # (B, 20, 3, 3)
        centre = scale[:, None, None] * self.rest_joints  # (B, 20, 3)
        # Rotation about the joint centre.
        local = make_transform(rot, centre - xp.einsum("bjik,bjk->bji", rot, centre))

        frames = [wrist] * NUM_FRAMES
        world = []
        for j in range(NUM_FINGER_JOINTS):
            p = int(self.parents[j])
            world.append((wrist if p < 0 else world[p]) @ local[:, j])
            if self.joint_frames[j] >= 0:
                frames[int(self.joint_frames[j])] = world[j]
        return xp.stack(frames, axis=1)

    def wrist_transform(
        self,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
    ) -> np.ndarray:
        """``(B, 4, 4)`` wrist transform from an axis-angle rotation and a translation (metres)."""
        like = self.rest_joints
        go, tr = _rows(global_orient, 3, like), _rows(transl, 3, like)
        batch = max(go.shape[0], tr.shape[0])
        return make_transform(axis_angle_to_matrix(_expand(go, batch)), _expand(tr, batch))

    def forward(
        self,
        joint_angles: np.ndarray | None = None,
        global_orient: np.ndarray | None = None,
        transl: np.ndarray | None = None,
        hand_scale: np.ndarray | None = None,
        *,
        wrist_transform: np.ndarray | None = None,
    ) -> ModelOutput:
        """Run the forward pass.

        Args:
            joint_angles: ``(B, 20)`` finger joint angles in radians (thumb, index,
                middle, ring, pinky; four joints each from the base). The 22 angles of
                the official labels are also accepted; the last two (wrist) are ignored,
                as in the official skinning.
            global_orient: ``(B, 3)`` axis-angle rotation of the hand about the wrist.
            transl: ``(B, 3)`` position of the wrist in metres.
            hand_scale: ``(B,)`` uniform scale of the hand about the wrist. Defaults to
                the file's ``hand_scale``.
            wrist_transform: ``(B, 4, 4)`` wrist transform with the translation in
                metres; replaces ``global_orient`` and ``transl``.

        Returns:
            Vertices ``(B, 788, 3)`` and the 21 landmarks of ``JOINT_NAMES`` as joints.
        """
        xp, like = backend_of(self.rest_joints), self.rest_joints
        angles = _rows(joint_angles, NUM_FINGER_JOINTS, like)
        if angles.shape[1] == NUM_FINGER_JOINTS + 2:
            angles = angles[:, :NUM_FINGER_JOINTS]
        if angles.shape[1] != NUM_FINGER_JOINTS:
            raise ValueError(f"joint_angles must have {NUM_FINGER_JOINTS} values")
        if wrist_transform is not None:
            if global_orient is not None or transl is not None:
                raise ValueError("Pass either wrist_transform or global_orient/transl")
            wrist = xp.asarray(wrist_transform, like=like).reshape(-1, 4, 4)
        else:
            wrist = self.wrist_transform(global_orient, transl)
        scale = _rows(hand_scale, None, like, self.hand_scale)[:, 0]

        batch = max(angles.shape[0], wrist.shape[0], scale.shape[0])
        angles, wrist = _expand(angles, batch), _expand(wrist, batch)
        scale = _expand(scale[:, None], batch)[:, 0]

        frames = self.frame_transforms(angles, wrist, scale)
        vertices = _skin(scale[:, None, None] * self.v_template, self.weights, frames)
        joints = _skin(scale[:, None, None] * self.rest_landmarks, self.landmark_weights, frames)
        return ModelOutput(vertices=vertices, joints=joints, faces=self.faces)


def _skin(points: np.ndarray, weights: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Linear blend skinning with transforms that act on rest positions directly."""
    xp = backend_of(points, frames)
    blended = xp.einsum("vf,bfik->bvik", weights, frames)
    return xp.einsum("bvik,bvk->bvi", blended[..., :3, :3], points) + blended[..., :3, 3]
