"""UHM, the Universal Hand Model (Moon et al., CVPR 2024): a high-resolution hand whose
identity is a latent code.

Official page: https://github.com/facebookresearch/UHM

The model is a mesh of a right hand and forearm (15930 vertices) on a skeleton of 24
joints. A latent code of 32 values gives the identity: a small network turns it into a
global scale, changes of the bone lengths and offsets of the vertices. A second network
gives pose-dependent offsets of the vertices, one set for each joint, from the rotations
of that joint and its neighbours; the result is posed with linear blend skinning. A
third network decodes a latent code of 32 values into a pose of the fingers.

The official files are in centimetres (mesh) and millimetres (skeleton); the output is
in metres. The left hand is the mirror image, with the pose parameters of the right hand.

The repository is under CC BY-NC 4.0 (non-commercial). The files are not bundled: take
``template.obj`` and ``template.pkl`` from the ``UHM`` folder of the official repository,
and download ``ckpt.pth`` (the weights, about 1 GB) from the link in its README.

Usage::

    uhm = hand2hand.load_model("uhm", side="right")
    out = uhm(id_code=np.zeros(32), hand_pose=np.zeros(69))  # 15930 vertices, 24 joints
    pose = uhm.decode_pose_code(np.zeros(32))  # a pose from the pose prior of the model
    out = uhm(hand_pose=pose, pose_format="matrix")

``hand_pose`` holds the rotations of the 23 joints after the wrist. Most of the weights
file belongs to the pose-dependent offsets; it stays on disk and is read as it is used.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from hand2hand.backend import backend_of, get_backend, is_tensor
from hand2hand.geometry import (
    as_rotations,
    axis_angle_to_matrix,
    check_pose_format,
    linear_blend_skinning,
    make_transform,
    rot6d_to_matrix,
)
from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.io.obj import load_obj
from hand2hand.io.torch_pickle import load_torch
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import ModelNotFoundError, PathLike, find_model_file

INFO = ModelInfo(
    name="uhm",
    display_name="UHM",
    url="https://github.com/facebookresearch/UHM",
    license="CC BY-NC 4.0 (non-commercial)",
    redistributable=False,
)

TEMPLATE_MESH = "template.obj"
TEMPLATE_RIG = "template.pkl"
WEIGHTS = "ckpt.pth"
_CANDIDATES = ("uhm", "uhm/UHM", "UHM/UHM", "UHM")
CM_TO_M = 1e-2
MM_TO_M = 1e-3
#: Tensors of the weights file from this size on stay on disk until they are used.
_MMAP_MIN_BYTES = 1 << 26

JOINT_NAMES = (
    "wrist",
    "thumb0", "thumb1", "thumb2", "thumb3", "thumb4",
    "index1", "index2", "index3", "index4",
    "middle1", "middle2", "middle3", "middle4",
    "ring1", "ring2", "ring3", "ring4",
    "pinky0", "pinky1", "pinky2", "pinky3", "pinky4",
    "forearm",
)  # fmt: skip
PARENTS = (-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 0, 10, 11, 12, 0, 14, 15, 16, 0, 18, 19, 20, 21, 0)
NUM_JOINTS = len(JOINT_NAMES)
#: Joints that the pose gives a rotation to: all but the wrist (the global orientation).
NUM_POSED = NUM_JOINTS - 1
NUM_HAND_POSE = 3 * NUM_POSED
ID_CODE_DIM = 32
POSE_CODE_DIM = 32
_HIDDEN = 256

# The pose correctives of a posed joint read the rotations of three joints (its parent,
# itself and its child; indices among the posed joints) wherever the flag is set.
_NEIGHBOURS = (
    (0, 0, 1), (0, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 0),
    (0, 5, 6), (5, 6, 7), (6, 7, 8), (7, 8, 0),
    (0, 9, 10), (9, 10, 11), (10, 11, 12), (11, 12, 0),
    (0, 13, 14), (13, 14, 15), (14, 15, 16), (15, 16, 0),
    (0, 17, 18), (17, 18, 19), (18, 19, 20), (19, 20, 21), (20, 21, 0),
    (0, 22, 0),
)  # fmt: skip
_NEIGHBOUR_FLAGS = (
    (0, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0),
    (0, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0),
    (0, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0),
    (0, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0),
    (0, 1, 1), (1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0),
    (0, 0, 0),
)  # fmt: skip
#: Posed joints whose correctives depend on the pose (the others read no rotation).
_ACTIVE = tuple(j for j, flags in enumerate(_NEIGHBOUR_FLAGS) if any(flags))
#: The fingertips, among the posed joints: the correctives ignore their rotations.
_TIPS = tuple(j - 1 for j, name in enumerate(JOINT_NAMES) if name.endswith("4"))
_POSE_FEATURES = 18

# The identity changes these components of the offsets of the joints from their
# parents (joint, axis), in the order of the output of the network after the scale.
_BONE_OUTPUTS = tuple(
    (f"{finger}{k}", axis)
    for k, axis in ((1, 0), (1, 2), (2, 0), (3, 0), (4, 0))
    for finger in ("index", "middle", "ring", "pinky", "thumb")
)

_STATE_SHAPES = {
    "id_decoder.scale.0.weight": (_HIDDEN, ID_CODE_DIM),
    "id_decoder.scale.0.bias": (_HIDDEN,),
    "id_decoder.scale.2.weight": (1 + len(_BONE_OUTPUTS), _HIDDEN),
    "id_decoder.scale.2.bias": (1 + len(_BONE_OUTPUTS),),
    "id_decoder.vertex.0.weight": (_HIDDEN, ID_CODE_DIM),
    "id_decoder.vertex.0.bias": (_HIDDEN,),
    "id_decoder.vertex.2.weight": ("3V", _HIDDEN),
    "id_decoder.vertex.2.bias": ("3V",),
    "pose_decoder.vertex.0.weight": (NUM_POSED * _HIDDEN, _POSE_FEATURES + ID_CODE_DIM, 1),
    "pose_decoder.vertex.0.bias": (NUM_POSED * _HIDDEN,),
    "pose_decoder.vertex.2.weight": ("69V", _HIDDEN, 1),
    "pose_decoder.mask": (NUM_POSED, "V"),
    "handposer_decoder.decoder.0.weight": (128, POSE_CODE_DIM),
    "handposer_decoder.decoder.0.bias": (128,),
    "handposer_decoder.decoder.2.weight": (128, 128),
    "handposer_decoder.decoder.2.bias": (128,),
    "handposer_decoder.decoder.4.weight": (NUM_POSED * 6, 128),
    "handposer_decoder.decoder.4.bias": (NUM_POSED * 6,),
}
_POSE_KEYS = tuple(k for k in _STATE_SHAPES if k.startswith("pose_decoder."))


def _to_2d(x, default_size: int, like):
    """``x`` as a ``(B, N)`` array of the type of ``like`` (zeros if None)."""
    xp = backend_of(like)
    if x is None:
        return xp.zeros((1, default_size), like=like)
    x = xp.asarray(x, like=like)
    return x[None] if x.ndim == 1 else x.reshape(-1, x.shape[-1])


def _expand(x, batch: int):
    if x.shape[0] not in (1, batch):
        raise ValueError(f"Inconsistent batch sizes: {x.shape[0]} vs {batch}")
    return backend_of(x).broadcast_to(x, (batch, *x.shape[1:]))


def _relu(x):
    return x * (x > 0)


def _cast(x, like):
    """``x`` in the floating-point type of ``like``."""
    return x.to(like.dtype) if is_tensor(x) else x.astype(like.dtype, copy=False)


def _state_dict(state: dict, num_vertices: int, pose_correctives: bool) -> dict:
    """The weights by name, checked against the sizes that the model expects."""
    if not isinstance(state, dict):
        raise ValueError("The UHM weights are not a dictionary of tensors")
    if isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    state = {(k[7:] if str(k).startswith("module.") else k): v for k, v in state.items()}
    sizes = {"V": num_vertices, "3V": 3 * num_vertices, "69V": 3 * NUM_POSED * num_vertices}
    out = {}
    for key, shape in _STATE_SHAPES.items():
        if key in _POSE_KEYS and not pose_correctives:
            continue
        if key not in state:
            raise ValueError(f"The UHM weights have no '{key}'")
        expected = tuple(sizes.get(n, n) for n in shape)
        if tuple(state[key].shape) != expected:
            raise ValueError(
                f"'{key}' of the UHM weights has shape {tuple(state[key].shape)}, "
                f"expected {expected}"
            )
        out[key] = state[key]
    return out


class UHM(HandModel):
    """UHM. Computes with NumPy, or with torch after ``.to("torch")``.

    Args:
        side: ``"right"`` or ``"left"`` (the mirror image of the model).
        model_dir: the directory with ``template.obj``, ``template.pkl`` and
            ``ckpt.pth``, or the model root. Defaults to ``$HAND2HAND_MODEL_DIR`` or
            ``./models``. The ``UHM`` folder of the official repository can be used as
            it is, once ``ckpt.pth`` has been put into it.
        pose_correctives: Load the pose-dependent offsets of the vertices (most of the
            weights file; kept on disk and read as they are used).
    """

    info = INFO
    joint_names = JOINT_NAMES

    def __init__(
        self,
        side: str = "right",
        model_dir: PathLike | None = None,
        *,
        pose_correctives: bool = True,
    ) -> None:
        rig = find_model_file(
            TEMPLATE_RIG,
            candidates=_CANDIDATES,
            model_dir=model_dir,
            model_name=INFO.display_name,
            download_url=INFO.url,
        )
        self.path = Path(rig).parent
        mesh, weights = self.path / TEMPLATE_MESH, self.path / WEIGHTS
        for path in (mesh, weights):
            if not path.is_file():
                raise ModelNotFoundError(
                    f"UHM model file '{path.name}' was not found next to {rig}. Take "
                    f"'{TEMPLATE_MESH}' and '{TEMPLATE_RIG}' from the UHM folder of "
                    f"{INFO.url} and download '{WEIGHTS}' from the link in its README."
                )
        with open(weights, "rb") as f:
            if f.read(4) == b"%PDF":
                raise ModelNotFoundError(
                    f"{weights} is not the weights of UHM but a PDF: the official link "
                    "returns a notice with the new location of the file. Open it and "
                    "download the file that it points to."
                )
        obj = load_obj(mesh)
        template = dict(load_legacy_pickle(rig))
        template.update(vertices=obj.vertices, faces=obj.faces, uvs=obj.uvs, uv_faces=obj.uv_faces)
        state = load_torch(weights, mmap_min=_MMAP_MIN_BYTES)
        self._init_from_dict(template, state, side, pose_correctives)

    @classmethod
    def from_dict(
        cls, template: dict, weights: dict, side: str = "right", *, pose_correctives: bool = True
    ) -> UHM:
        """Build from the contents of the files (e.g. for tests).

        Args:
            template: ``vertices`` ``(V, 3)`` in centimetres and ``faces`` (and optionally
                ``uvs``, ``uv_faces``) of ``template.obj``, with ``local_pose``,
                ``global_pose`` ``(24, 4, 4)`` in millimetres and ``skinning_weight``
                ``(V, 24)`` of ``template.pkl``.
            weights: the tensors of ``ckpt.pth`` by name, as arrays.
        """
        obj = cls.__new__(cls)
        obj.path = None
        obj._init_from_dict(template, weights, side, pose_correctives)
        return obj

    def _init_from_dict(self, template: dict, state: dict, side: str, pose_correctives: bool):
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right' or 'left', got {side!r}")
        self.side = side
        f8 = lambda value: np.array(value, dtype=np.float64)  # noqa: E731

        self.v_template = f8(template["vertices"]).reshape(-1, 3) * CM_TO_M
        n = self.v_template.shape[0]
        faces = np.asarray(template["faces"], dtype=np.int64).reshape(-1, 3)
        self._uvs = template.get("uvs")
        self._uv_faces = template.get("uv_faces")
        if side == "left":  # mirrored at the output, which turns the faces over
            faces = np.ascontiguousarray(faces[:, ::-1])
            if self._uv_faces is not None:
                self._uv_faces = np.ascontiguousarray(np.asarray(self._uv_faces)[:, ::-1])
        self._faces = faces
        flip = np.array([-1.0, 1.0, 1.0]) if side == "left" else np.ones(3)
        self.flip = flip
        self.mirror = np.outer(flip, flip)  # M R M of a rotation, element by element
        self.weights = f8(template["skinning_weight"]).reshape(n, NUM_JOINTS)
        self.parents = np.array(PARENTS, dtype=np.int64)

        local, world = f8(template["local_pose"]), f8(template["global_pose"])
        if local.shape != (NUM_JOINTS, 4, 4) or world.shape != (NUM_JOINTS, 4, 4):
            raise ValueError("Unexpected skeleton in the UHM template")
        self.local_rot = local[:, :3, :3]
        self.local_offset = local[:, :3, 3] * MM_TO_M
        self.root_rest = world[0, :3, :3]
        # The inverse of the rest pose, whose translation grows with the global scale.
        self.rest_inv_rot = np.linalg.inv(world[:, :3, :3])
        self.rest_inv_offset = -(self.rest_inv_rot @ (world[:, :3, 3] * MM_TO_M)[..., None])[..., 0]

        state = _state_dict(state, n, pose_correctives)
        for name, key in (("scale", "id_decoder.scale"), ("shape", "id_decoder.vertex")):
            for layer in (0, 2):
                setattr(self, f"_{name}_w{layer}", f8(state[f"{key}.{layer}.weight"]))
                setattr(self, f"_{name}_b{layer}", f8(state[f"{key}.{layer}.bias"]))
        self._shape_w2 *= MM_TO_M
        self._shape_b2 *= MM_TO_M
        # Outputs of the scale network after the first -> offsets of the joints (metres).
        bones = np.zeros((NUM_JOINTS * 3, len(_BONE_OUTPUTS)))
        for k, (joint, axis) in enumerate(_BONE_OUTPUTS):
            bones[JOINT_NAMES.index(joint) * 3 + axis, k] = CM_TO_M
        self._bone_w = bones @ self._scale_w2[1:]
        self._bone_b = bones @ self._scale_b2[1:]
        self._scale_w2, self._scale_b2 = self._scale_w2[:1], self._scale_b2[:1]
        for layer in (0, 2, 4):
            key = f"handposer_decoder.decoder.{layer}"
            setattr(self, f"_poser_w{layer}", f8(state[f"{key}.weight"]))
            setattr(self, f"_poser_b{layer}", f8(state[f"{key}.bias"]))

        self.has_pose_correctives = pose_correctives
        if pose_correctives:
            features = _POSE_FEATURES + ID_CODE_DIM
            w = f8(state["pose_decoder.vertex.0.weight"]).reshape(NUM_POSED, _HIDDEN, features)
            b = f8(state["pose_decoder.vertex.0.bias"]).reshape(NUM_POSED, _HIDDEN)
            active = list(_ACTIVE)
            self._pose_w0, self._pose_b0 = w[active], b[active]
            # (23, 3 V, 256), possibly on disk: only the joints of _ACTIVE are read.
            self._pose_w2 = state["pose_decoder.vertex.2.weight"].reshape(NUM_POSED, 3 * n, _HIDDEN)
            mask = f8(state["pose_decoder.mask"])
            self._pose_mask = np.maximum(mask, 0.0)[active] * MM_TO_M
            flags = np.array(_NEIGHBOUR_FLAGS, dtype=np.float64)[active]
            self._neighbour_flags = np.repeat(flags, 6, axis=1)  # (A, 18)
            self._neighbours = np.array(_NEIGHBOURS, dtype=np.int64)[active]
            rested = np.ones(NUM_POSED)
            rested[list(_TIPS)] = 0.0
            self._pose_dof = rested[:, None]
            self._identity_6d = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    # --- HandModel interface ---------------------------------------------------------

    @property
    def num_vertices(self) -> int:
        return self.v_template.shape[0]

    @property
    def faces(self) -> np.ndarray:
        return self._faces

    @property
    def num_betas(self) -> int:
        return ID_CODE_DIM

    @property
    def uvs(self):
        """``(T, 2)`` texture coordinates of the template (None if the mesh has none)."""
        return self._uvs

    @property
    def uv_faces(self):
        """``(F, 3)`` indices into :attr:`uvs` for the corners of :attr:`faces`."""
        return self._uv_faces

    def to(self, backend: str | None = None, *, device=None, dtype=None) -> UHM:
        """See :meth:`HandModel.to`. With torch, the weights of the pose correctives (a
        large array kept on disk for NumPy) are loaded onto the device, in their own
        precision (float32)."""
        model = super().to(backend, device=device, dtype=dtype)
        if model.has_pose_correctives and model.backend == "torch":
            if isinstance(self._pose_w2, np.memmap):
                torch = get_backend("torch").torch
                model._pose_w2 = torch.from_numpy(np.array(self._pose_w2)).to(device)
        return model

    # --- forward ---------------------------------------------------------------------

    def decode_pose_code(self, pose_code):
        """A pose of the fingers from a latent code (the pose prior of the model).

        Args:
            pose_code: ``(B, 32)`` or ``(32,)``, e.g. drawn from a normal distribution.

        Returns:
            ``(B, 23, 3, 3)`` rotation matrices: ``hand_pose`` for
            ``pose_format="matrix"``.
        """
        like = self.v_template
        x = _to_2d(pose_code, POSE_CODE_DIM, like)
        x = _relu(x @ self._poser_w0.T + self._poser_b0)
        x = _relu(x @ self._poser_w2.T + self._poser_b2)
        x = x @ self._poser_w4.T + self._poser_b4
        # The six values are the first two rows of the matrix.
        rows = rot6d_to_matrix(x.reshape(x.shape[0], NUM_POSED, 6))
        return backend_of(like).einsum("bjrc->bjcr", rows)

    def bones(self, id_code):
        """What the identity code sets in the skeleton.

        Returns:
            ``(scale (B, 1), bone_offsets (B, 24, 3))``: the global scale, and the changes
            of the offsets of the joints from their parents (metres, before the scale).
        """
        xp = backend_of(self.v_template)
        hidden = _relu(id_code @ self._scale_w0.T + self._scale_b0)
        scale = xp.exp((hidden @ self._scale_w2.T + self._scale_b2) * math.log(2.0))
        bones = hidden @ self._bone_w.T + self._bone_b
        return scale, bones.reshape(id_code.shape[0], NUM_JOINTS, 3)

    @staticmethod
    def _rows(index):
        """The rows of the last layers (three for each vertex) of the vertices ``index``."""
        index = np.asarray(index, dtype=np.int64).reshape(-1)
        return (index[:, None] * 3 + np.arange(3)).reshape(-1)

    def vertex_offsets(self, id_code, index=None):
        """``(B, N, 3)`` offsets of the template vertices for the identity (metres, before
        the scale); of the vertices ``index`` only, if given."""
        hidden = _relu(id_code @ self._shape_w0.T + self._shape_b0)
        weights, bias = self._shape_w2, self._shape_b2
        if index is not None:
            rows = self._rows(index)
            weights, bias = weights[rows], bias[rows]
        return (hidden @ weights.T + bias).reshape(id_code.shape[0], -1, 3)

    def identity(self, id_code):
        """``(scale, bone_offsets, vertex_offsets)``: see :meth:`bones` and
        :meth:`vertex_offsets`."""
        return (*self.bones(id_code), self.vertex_offsets(id_code))

    def pose_offsets(self, id_code, finger_rot, index=None):
        """``(B, N, 3)`` pose-dependent offsets of the template vertices (metres); of the
        vertices ``index`` only, if given.

        For each joint, a network reads the rotations of the joint and its neighbours
        (as the first two rows of the matrices, minus those of the identity) and the
        identity code. What it gives for the rest pose is subtracted, and the offsets of
        the joints are added up with a weight for each vertex.
        """
        xp, like = backend_of(self.v_template), self.v_template
        batch = finger_rot.shape[0]
        rows = xp.concatenate([finger_rot[..., 0, :], finger_rot[..., 1, :]], axis=-1)
        rows = (rows - self._identity_6d) * self._pose_dof  # (B, 23, 6)
        active = len(_ACTIVE)
        near = rows[:, self._neighbours.reshape(-1)].reshape(batch, active, _POSE_FEATURES)
        near = near * self._neighbour_flags
        code = xp.broadcast_to(id_code[:, None], (batch, active, ID_CODE_DIM))

        def hidden(pose):
            x = xp.concatenate([pose, code], axis=-1)
            return _relu(xp.einsum("jhk,bjk->bjh", self._pose_w0, x) + self._pose_b0)

        change = hidden(near) - hidden(near * 0.0)  # the last layer's bias cancels
        mask = self._pose_mask
        if index is not None:
            index = np.asarray(index, dtype=np.int64).reshape(-1)
            mask, selected = mask[:, index], self._rows(index)
        out = xp.zeros((batch, mask.shape[1], 3), like=like)
        for k, joint in enumerate(_ACTIVE):
            weights, hidden_change = self._pose_w2[joint], change[:, k]
            if index is not None:
                weights = weights[selected]
            if is_tensor(weights) or isinstance(self._pose_w2, np.memmap):
                # The weights read from the file stay in their own precision (float32).
                hidden_change = _cast(hidden_change, weights)
            offsets = _cast(hidden_change @ weights.T, like)
            out = out + offsets.reshape(batch, -1, 3) * mask[k][:, None]
        return out

    def posed(self, id_code, global_rot, finger_rot, index=None, *, apply_correctives=True):
        """Vertices and joints before the translation.

        Args:
            id_code: ``(B, 32)``.
            global_rot: ``(B, 1, 3, 3)`` rotation of the hand about the wrist.
            finger_rot: ``(B, 23, 3, 3)`` rotations of the other joints.
            index: the vertices to compute (all of them by default; an empty list for
                the joints alone).

        Returns:
            ``(vertices (B, N, 3), joints (B, 24, 3))``.
        """
        scale, bone_offsets = self.bones(id_code)
        # The model is a right hand: a left one is its mirror image, M R M for M R.
        joints, transforms = self.skeleton(
            scale, bone_offsets, global_rot * self.mirror, finger_rot
        )
        template, weights = self.v_template, self.weights
        if index is not None:
            index = np.asarray(index, dtype=np.int64).reshape(-1)
            template, weights = template[index], weights[index]
        rest = template + self.vertex_offsets(id_code, index)
        if apply_correctives and self.has_pose_correctives:
            rest = rest + self.pose_offsets(id_code, finger_rot, index)
        vertices = linear_blend_skinning(rest * scale[:, None], weights, transforms)
        return vertices * self.flip, joints * self.flip

    def skeleton(self, scale, bone_offsets, global_rot, finger_rot):
        """Posed joints and skinning transforms.

        Args:
            scale: ``(B, 1)`` global scale of the identity.
            bone_offsets: ``(B, 24, 3)`` changes of the offsets of the joints.
            global_rot: ``(B, 1, 3, 3)`` rotation of the hand about the wrist.
            finger_rot: ``(B, 23, 3, 3)`` rotations of the other joints.

        Returns:
            ``(joints (B, 24, 3), transforms (B, 24, 4, 4))``.
        """
        xp, like = backend_of(self.v_template), self.v_template
        batch = finger_rot.shape[0]
        offsets = (self.local_offset + bone_offsets) * scale[:, None]
        root = make_transform(global_rot[:, 0] @ self.root_rest, xp.zeros((batch, 3), like=like))
        local = make_transform(self.local_rot[1:] @ finger_rot, offsets[:, 1:])
        world = [root]
        for j in range(1, NUM_JOINTS):
            world.append(world[PARENTS[j]] @ local[:, j - 1])
        world = xp.stack(world, axis=1)
        rest_rot = xp.broadcast_to(self.rest_inv_rot, (batch, NUM_JOINTS, 3, 3))
        rest_inv = make_transform(rest_rot, self.rest_inv_offset * scale[:, None])
        return world[..., :3, 3], world @ rest_inv

    def forward(
        self,
        id_code=None,
        hand_pose=None,
        global_orient=None,
        transl=None,
        *,
        pose_format: str = "axis_angle",
        apply_correctives: bool = True,
    ) -> ModelOutput:
        """Compute the vertices and the joints.

        Args:
            id_code: ``(B, 32)`` or ``(32,)`` identity code (zeros by default; the model
                is trained with codes from a normal distribution).
            hand_pose: ``(B, 69)`` or ``(69,)`` axis-angle rotations of the 23 joints
                after the wrist, in the order of :data:`JOINT_NAMES` (the fingertips and
                the forearm included). For a left hand they are those of the right hand
                that it mirrors.
            global_orient: ``(B, 3)`` or ``(3,)`` axis-angle rotation of the hand about
                the wrist.
            transl: ``(B, 3)`` or ``(3,)`` translation in metres.
            pose_format: ``"matrix"`` if ``hand_pose`` ``(B, 23, 3, 3)`` and
                ``global_orient`` ``(B, 3, 3)`` are rotation matrices, or ``"rot6d"`` if
                they are 6D rotations ``(B, 23, 6)`` and ``(B, 6)``.
            apply_correctives: Apply the pose correctives (if they were loaded).

        Returns:
            Vertices, the 24 joints, and ``full_pose`` ``(B, 72)``: the axis-angle pose
            of all joints (None for rotation matrices).
        """
        xp, like = backend_of(self.v_template), self.v_template
        id_code = _to_2d(id_code, ID_CODE_DIM, like)
        if id_code.shape[1] != ID_CODE_DIM:
            raise ValueError(f"id_code must have {ID_CODE_DIM} values")
        transl = _to_2d(transl, 3, like)
        if check_pose_format(pose_format):
            global_rot = as_rotations(global_orient, 1, "global_orient", like, pose_format)
            finger_rot = as_rotations(hand_pose, NUM_POSED, "hand_pose", like, pose_format)
            batch = max(x.shape[0] for x in (id_code, transl, global_rot, finger_rot))
            global_rot, finger_rot = _expand(global_rot, batch), _expand(finger_rot, batch)
            full_pose = None
        else:
            hand_pose = _to_2d(hand_pose, NUM_HAND_POSE, like)
            if hand_pose.shape[1] != NUM_HAND_POSE:
                raise ValueError(f"hand_pose must have {NUM_HAND_POSE} values")
            global_orient = _to_2d(global_orient, 3, like)
            batch = max(x.shape[0] for x in (id_code, hand_pose, global_orient, transl))
            hand_pose, global_orient = _expand(hand_pose, batch), _expand(global_orient, batch)
            full_pose = xp.concatenate([global_orient, hand_pose], axis=1)
            global_rot = axis_angle_to_matrix(global_orient)[:, None]
            finger_rot = axis_angle_to_matrix(hand_pose.reshape(batch, NUM_POSED, 3))
        id_code, transl = _expand(id_code, batch), _expand(transl, batch)

        vertices, joints = self.posed(
            id_code, global_rot, finger_rot, apply_correctives=apply_correctives
        )
        return ModelOutput(
            vertices=vertices + transl[:, None],
            joints=joints + transl[:, None],
            faces=self._faces,
            full_pose=full_pose,
        )

    def __call__(self, *args, **kwargs) -> ModelOutput:
        return self.forward(*args, **kwargs)
