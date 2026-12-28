"""SOMA-X (NVIDIA), hand and body: a wrapper around the official ``soma`` package.

Unlike the other models, SOMA is not reimplemented here: the forward pass is that of
``soma.SOMAHandLayer`` and ``soma.SOMALayer`` (``pip install hand2hand[soma]``; needs
Python 3.10+ and PyTorch). This module only gives them the interface of the other models:
metres, NumPy or torch arrays in and out, and the usual parameter names.

The assets are downloaded from Hugging Face by ``soma`` on first use, unless they are
found in the model directory (``<model_dir>/soma`` holding ``SOMAHand.npz``).

SOMA can take its identity (the rest shape) from another model: with ``identity="mano"``
the betas are those of MANO, and the hand is the MANO hand in the mesh and skeleton of
SOMA. This is how the official conversions to SOMA work.

Usage::

    hand = hand2hand.load_model("soma", side="right")  # 2859 vertices, 25 joints
    body = hand2hand.load_model("soma", part="body")  # 18056 vertices, 77 joints
    out = body(betas=np.zeros(128), body_pose=np.zeros(228))
"""

from __future__ import annotations

import copy
import functools
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from hand2hand.backend import is_tensor
from hand2hand.models.base import HandModel, ModelInfo, ModelOutput
from hand2hand.paths import PathLike, resolve_model_dir

SIDES = ("right", "left")
PARTS = ("hand", "body")
LODS = ("mid", "low", "xlo")
FINGERS = ("thumb", "index", "middle", "ring", "pinky")
# The thumb has three joints and the other fingers four (the first is in the palm); each
# finger ends in a joint at the fingertip.
HAND_JOINT_NAMES = ("wrist",) + tuple(
    f"{finger}{k}" if k != "tip" else f"{finger}_tip"
    for finger in FINGERS
    for k in ((1, 2, 3, "tip") if finger == "thumb" else (1, 2, 3, 4, "tip"))
)
JOINT_NAMES = HAND_JOINT_NAMES  # of the hand
NUM_JOINTS = len(HAND_JOINT_NAMES)  # 25
NUM_BETAS = 20  # of the hand, with the identity of SOMA
NUM_HAND_POSE = (NUM_JOINTS - 1) * 3
NUM_BONE_SCALES = NUM_JOINTS - 1
NUM_BODY_JOINTS = 77
NUM_BODY_POSE = (NUM_BODY_JOINTS - 1) * 3
NUM_BODY_BETAS = 128  # with the identity of SOMA
ASSET_DIRS = ("soma", "soma-x", "SOMA-X")
ASSET_FILE = "SOMAHand.npz"
#: Models that can give SOMA its identity, by part.
IDENTITIES = {"hand": ("soma", "mano"), "body": ("soma", "smpl", "smplx")}

_INSTALL = (
    "The SOMA-X model needs the official package: pip install 'hand2hand[soma]' "
    "(Python 3.10 or newer; installs PyTorch)."
)


def find_assets(model_dir: PathLike | None = None) -> Path:
    """The directory of the SOMA-X assets: under the model root if they are there,
    otherwise the copy that the ``soma`` package downloads from Hugging Face."""
    root = resolve_model_dir(model_dir)
    for rel in ("", *ASSET_DIRS):
        if (root / rel / ASSET_FILE).is_file():
            return root / rel
    return _downloaded_assets()


@functools.lru_cache(maxsize=1)
def _downloaded_assets() -> Path:
    import soma

    return Path(soma.get_assets_dir())


def _identity_file(identity: str, model_dir: PathLike | None, **options: Any) -> Path:
    """The file of the model that gives the identity, found as that model finds it."""
    from hand2hand.models.registry import get_model_class

    return Path(get_model_class(identity)(model_dir=model_dir, **options).path)


class SOMA(HandModel):
    """SOMA-X: ``SOMA(side=...)`` is a hand, ``SOMA(part="body")`` the whole body.

    Args:
        side: ``"right"`` or ``"left"`` for a hand.
        model_dir: Model root; the assets are looked for in ``<model_dir>/soma``.
        lod: Level of detail of the mesh: ``"mid"`` (hand 2859 vertices, body 18056),
            ``"low"`` (718 / 4505) or ``"xlo"`` (134 / 612).
        part: ``"hand"`` (default) or ``"body"``.
        identity: The model that the rest shape comes from: ``"soma"`` (default) or, for
            a hand, ``"mano"``; for a body, ``"smpl"`` or ``"smplx"``. The
            ``betas`` are then those of that model, whose file is needed.
        identity_path: File of that model. By default it is looked for in ``model_dir``.
        gender: Of the body model that gives the identity.

    The model computes with torch internally. As a NumPy model (the default) it takes and
    returns NumPy arrays in double precision; ``model.to("torch")`` takes and returns
    tensors and is differentiable. Pose correctives are not applied.
    """

    info: ClassVar[ModelInfo] = ModelInfo(
        name="soma",
        display_name="SOMA-X",
        url="https://github.com/NVlabs/SOMA-X",
        license="Apache-2.0",
        redistributable=True,
    )
    joint_names: ClassVar[tuple[str, ...]] = HAND_JOINT_NAMES
    part: ClassVar[str] = "hand"
    #: Name and size of the pose argument after ``global_orient``.
    pose_name: ClassVar[str] = "hand_pose"
    pose_size: ClassVar[int] = NUM_HAND_POSE

    def __new__(cls, *args: Any, part: str | None = None, **kwargs: Any):
        if cls is SOMA:
            if part is not None and part not in PARTS:
                raise ValueError(f"part must be one of {PARTS}, got {part!r}")
            cls = SOMABody if part == "body" else SOMAHand
        return object.__new__(cls)

    # --- shared by the hand and the body ------------------------------------------------

    def _setup(self, layer, identity: str, lod: str) -> None:
        import torch

        self.identity = identity
        self.lod = lod
        self._layer = _cast(layer.eval().requires_grad_(False), None, torch.float64)
        self._backend = "numpy"
        self._prepared = None  # the identities that the layer is ready to pose
        self.faces = layer.faces.cpu().numpy().astype(np.int64)
        self.num_vertices = int(layer.bind_shape.shape[0])
        self.num_betas = int(layer.identity_model.num_identity_coeffs)
        #: Number of bone-length scales (only with the identity of SOMA).
        self.num_bone_scales = self._count_bone_scales(layer) if identity == "soma" else 0

    @property
    def backend(self) -> str:
        return self._backend

    def to(self, backend: str | None = None, *, device: Any = None, dtype: Any = None) -> SOMA:
        import torch

        backend = backend or self._backend
        if backend not in ("numpy", "torch"):
            raise ValueError(f"backend must be 'numpy' or 'torch', got {backend!r}")
        if backend == "numpy":
            device, dtype = "cpu", torch.float64 if dtype is None else _torch_dtype(dtype)
        else:
            dtype = torch.float32 if dtype is None else _torch_dtype(dtype)
        if self._prepared is None:
            # The layer may hold an identity that gradients are tracked for, which cannot
            # be copied: replace it.
            with torch.no_grad():
                self._prepare_layer(self._like.new_zeros((1, self.num_betas)))
        model = copy.copy(self)
        # The layer caches the last identity, so every copy of the model has its own.
        model._layer = _cast(_copy_layer(self._layer), device, dtype)
        model._backend = backend
        model._prepared = None
        return model

    @property
    def _like(self):
        return self._layer.bind_shape

    def forward(
        self,
        betas: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        bone_scales: Any = None,
        **pose: Any,
    ) -> ModelOutput:
        unknown = set(pose) - {self.pose_name}
        if unknown:
            raise TypeError(f"Unexpected arguments for SOMA ({self.part}): {sorted(unknown)}")
        joints, vertices = self.evaluate(
            betas, pose.get(self.pose_name), global_orient, transl, bone_scales
        )
        return ModelOutput(vertices=vertices, joints=joints, faces=self.faces)

    def evaluate(
        self,
        betas: Any = None,
        pose: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        bone_scales: Any = None,
        *,
        vertices: bool = True,
        index: Any = None,
    ) -> tuple[Any, Any]:
        """``(joints, vertices)`` in the model's backend, for ``pose`` after the root.

        Without ``vertices`` only the skeleton is evaluated and the second value is None;
        with ``index``, only those vertices are.
        """
        import torch

        like = self._like
        if bone_scales is not None and not self.num_bone_scales:
            raise ValueError(f"bone_scales need the identity of SOMA, not {self.identity!r}")
        given = [betas, pose, global_orient, transl, bone_scales]
        sizes = (self.num_betas, self.pose_size, 3, 3, self.num_bone_scales)
        rows = [None if v is None else _rows(v, like, size) for v, size in zip(given, sizes)]
        batch = max([r.shape[0] for r in rows if r is not None], default=1)
        betas, pose, global_orient, transl, bone_scales = (
            like.new_zeros((batch, size)) if r is None else r.expand(batch, size)
            for r, size in zip(rows, sizes)
        )
        if given[4] is None:
            bone_scales = None
        # The layer tracks gradients on its own, so that is switched off unless asked for.
        tracked = any(is_tensor(v) and v.requires_grad for v in given)
        with torch.set_grad_enabled(tracked):
            self._prepare(betas, bone_scales)
            poses = torch.cat((global_orient, pose), dim=1).reshape(batch, -1, 3)
            joints, verts = self._pose(poses, transl, vertices, index)
        if self._backend == "numpy":
            joints = joints.detach().cpu().numpy()
            verts = None if verts is None else verts.detach().cpu().numpy()
        return joints, verts

    def _prepare(self, betas, bone_scales) -> None:
        """Make the layer ready to pose the identities of the batch.

        Preparing an identity (fitting the skeleton to its shape) costs much more than
        posing it, so each distinct identity is prepared once, and not again while the
        identities stay the same from one call to the next.
        """
        import torch

        layer, batch = self._layer, betas.shape[0]
        tracked = betas.requires_grad or (bone_scales is not None and bone_scales.requires_grad)
        last = None if tracked else self._prepared
        if (
            last is not None
            and last[0].shape == betas.shape
            and torch.equal(last[0], betas)
            and (bone_scales is None) == (last[1] is None)
            and (bone_scales is None or torch.equal(last[1], bone_scales))
        ):
            return
        distinct, inverse = torch.unique(betas.detach(), dim=0, return_inverse=True)
        if len(distinct) == batch:
            self._prepare_layer(betas)
        else:
            rows = torch.arange(batch, device=inverse.device)
            first = torch.full_like(distinct[:, 0], batch, dtype=rows.dtype)
            first = first.scatter_reduce(0, inverse, rows, "amin")
            self._prepare_layer(betas[first])
            if len(distinct) > 1:
                rest = layer._cached_rest_shape[inverse]
                bind = layer._cached_bind_transforms_world[inverse]
                layer._cached_rest_shape, layer._cached_bind_transforms_world = rest, bind
                layer.batched_skinning.rebind(bind, rest)
        # Applied when posing, as scales of the bone lengths.
        layer._cached_scale_params = bone_scales
        self._prepared = (
            None
            if tracked
            else (betas.clone(), None if bone_scales is None else bone_scales.clone())
        )


class SOMAHand(SOMA):
    """The SOMA-X hand (see :class:`SOMA`).

    ``forward`` takes ``betas`` (20 identity coefficients, or the 10 of MANO),
    ``hand_pose`` (72: axis-angle rotations of the 24 finger joints, relative to the flat
    hand), ``global_orient`` (rotation of the wrist, as in ``soma``: in the frame of the
    wrist in the T-pose, ``wrist_frame``), ``transl`` (position of the wrist in metres)
    and ``bone_scales`` (24 scales of the bone lengths; 1 = unchanged). It returns the
    vertices and the 25 joints in metres.
    """

    def __init__(
        self,
        side: str = "right",
        model_dir: PathLike | None = None,
        lod: str = "mid",
        *,
        part: str | None = None,
        identity: str = "soma",
        identity_path: PathLike | None = None,
    ) -> None:
        if side not in SIDES:
            raise ValueError(f"side must be one of {SIDES}, got {side!r}")
        _check(lod, identity, "hand")
        soma = _import_soma()
        self.side = side
        options = {}
        if identity != "soma":
            path = identity_path or _identity_file(identity, model_dir, side=side)
            options = {"model_path": str(path)}
        layer = soma.SOMAHandLayer(
            data_root=find_assets(model_dir),
            hand_type=side,
            device="cpu",
            identity_model_type=identity,
            identity_model_kwargs=options,
            mode="torch",  # plain PyTorch skinning: differentiable, any precision
            lod=lod,
            correctives_model_path=None,
        )
        self._setup(layer, identity, lod)
        self.parents = layer.joint_parent_ids.cpu().numpy().astype(np.int64)
        # ``global_orient`` is expressed in this frame (the wrist of the T-pose): the hand
        # turns by ``wrist_frame.T @ R @ wrist_frame`` about the wrist.
        self.wrist_frame = layer.t_pose_world[0, :3, :3].cpu().numpy().astype(np.float64)

    @staticmethod
    def _count_bone_scales(layer) -> int:
        return NUM_BONE_SCALES

    def _prepare_layer(self, betas) -> None:
        self._layer.prepare_identity(betas, scale_params=None, repose_to_bind_pose=False)

    def _pose(self, poses, transl, vertices: bool, index: Any):
        out = self._layer.pose(poses, global_translation=transl, fk_only=not vertices)
        verts = out["vertices"] if vertices else None
        if verts is not None and index is not None:
            verts = verts[:, index]
        return out["joints"], verts


class SOMABody(SOMA):
    """The SOMA-X body (see :class:`SOMA`).

    ``forward`` takes ``betas`` (128 identity coefficients, or the betas of the model that
    gives the identity), ``body_pose`` (228: axis-angle rotations of the 76 joints after
    the hips, fingers and face included, relative to the T-pose), ``global_orient``
    (rotation of the hips), ``transl`` (position of the hips in metres) and
    ``bone_scales`` (scales of the limb and finger bones; 1 = unchanged). It returns the
    vertices and the 77 joints (``joint_names``) in metres.
    """

    part: ClassVar[str] = "body"
    pose_name: ClassVar[str] = "body_pose"
    pose_size: ClassVar[int] = NUM_BODY_POSE
    side = None

    def __init__(
        self,
        side: str | None = None,
        model_dir: PathLike | None = None,
        lod: str = "mid",
        *,
        part: str | None = None,
        identity: str = "soma",
        identity_path: PathLike | None = None,
        gender: str = "neutral",
    ) -> None:
        _check(lod, identity, "body")
        soma = _import_soma()
        options = {}
        self.gender = None
        if identity != "soma":
            path = identity_path or _identity_file(identity, model_dir, gender=gender)
            options = {"model_path": str(path), "gender": gender}
            self.gender = gender
        layer = soma.SOMALayer(
            data_root=find_assets(model_dir),
            device="cpu",
            identity_model_type=identity,
            identity_model_kwargs=options,
            mode="torch",
            lod=lod,
            correctives_model_path=None,
        )
        self._setup(layer, identity, lod)
        # The joints that are returned: all but the virtual root.
        self.joint_names = tuple(str(name) for name in layer._public_joint_names[1:])
        self.parents = layer.output_joint_parent_ids.cpu().numpy().astype(np.int64)[1:] - 1
        #: ``(V,)`` index into ``joint_names`` of the joint each vertex mainly follows.
        weights = layer.public_skinning_weights()[:, 1:]
        self.dominant_joint = weights.argmax(dim=1).cpu().numpy().astype(np.int64)

    @staticmethod
    def _count_bone_scales(layer) -> int:
        return int(layer.num_scale_params)

    def _prepare_layer(self, betas) -> None:
        self._layer.prepare_identity(betas, scale_params=None, repose_to_bind_pose=True)

    def _pose(self, poses, transl, vertices: bool, index: Any):
        import torch

        layer, skinning = self._layer, self._layer.batched_skinning
        if not vertices:
            out = layer.pose(poses, transl=transl, apply_correctives=False, fk_only=True)
            return out["joints"], None
        select = slice(None) if index is None else torch.as_tensor(np.asarray(index))

        def skin(world_transforms, **_):
            """The same blend as the layer's, by one matrix product per frame instead of
            one copy of the mesh per joint, and for the chosen vertices only."""
            bone = world_transforms @ skinning.inverse_bind_transform
            rest = skinning.bind_shapes
            rest = (rest if rest.ndim == 3 else rest[None])[:, select]
            weights = skinning.skinning_weights[select].to(bone.dtype)
            blend = (weights @ bone[..., :3, :].reshape(bone.shape[0], bone.shape[1], 12)).reshape(
                bone.shape[0], -1, 3, 4
            )
            return (blend[..., :3] @ rest[..., None])[..., 0] + blend[..., 3]

        # Instance attribute for the time of this call: the layer's own blend makes a
        # copy of the mesh for every joint, which is slow for a whole body.
        skinning.linear_blend_skinning = skin
        try:
            out = layer.pose(poses, transl=transl, apply_correctives=False)
        finally:
            del skinning.linear_blend_skinning
        return out["joints"], out["vertices"]


def _import_soma():
    try:
        import soma
        import torch  # noqa: F401
    except ImportError as error:
        raise ImportError(_INSTALL) from error
    return soma


def _check(lod: str, identity: str, part: str) -> None:
    if lod not in LODS:
        raise ValueError(f"lod must be one of {LODS}, got {lod!r}")
    if identity not in IDENTITIES[part]:
        raise ValueError(
            f"identity of a SOMA {part} must be one of {IDENTITIES[part]}, got {identity!r}"
        )


def _cast(layer, device: Any, dtype: Any):
    """``layer.to(device, dtype)``, also for the tensors that its modules keep as plain
    attributes (some identity models do), which ``Module.to`` leaves as they are."""
    import torch

    layer = layer.to(device=device, dtype=dtype)
    for module in layer.modules():
        for name, value in list(vars(module).items()):
            if torch.is_tensor(value) and value.layout == torch.strided:
                keep = None if value.is_floating_point() else value.dtype
                setattr(module, name, value.to(device=device, dtype=keep or dtype))
    return layer


def _copy_layer(layer):
    """A deep copy of a layer. Sparse tensors cannot be copied, and are shared instead:
    they are constants of the rig."""
    import torch

    memo: dict[int, Any] = {}
    seen: set[int] = set()

    def share(value: Any, depth: int = 0) -> None:
        if id(value) in seen or depth > 6:
            return
        seen.add(id(value))
        if torch.is_tensor(value):
            if value.layout != torch.strided:
                memo[id(value)] = value
        elif isinstance(value, dict):
            for item in value.values():
                share(item, depth + 1)
        elif isinstance(value, (list, tuple)):
            for item in value:
                share(item, depth + 1)
        elif hasattr(value, "__dict__") and not isinstance(value, type):
            share(vars(value), depth + 1)

    share(layer)
    return copy.deepcopy(layer, memo)


def _torch_dtype(dtype: Any):
    import torch

    return dtype if isinstance(dtype, torch.dtype) else getattr(torch, np.dtype(dtype).name)


def _rows(value: Any, like, size: int):
    """``value`` as a ``(B, size)`` tensor like ``like``, padded with zeros."""
    import torch

    if not is_tensor(value):
        value = torch.as_tensor(np.array(value, dtype=np.float64))
    value = value.to(device=like.device, dtype=like.dtype)
    value = value[None] if value.ndim == 1 else value.reshape(-1, value.shape[-1])
    if value.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {value.shape[1]}")
    if value.shape[1] < size:
        value = torch.nn.functional.pad(value, (0, size - value.shape[1]))
    return value
