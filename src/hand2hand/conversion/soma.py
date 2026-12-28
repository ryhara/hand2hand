"""SOMA-X adapters for conversion: the hand and the whole body.

The model is the official ``soma`` layer (see :mod:`hand2hand.models.soma`), which
computes with torch. The adapters take and return arrays of their own backend, like the
others, so the fits can evaluate them either way.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from hand2hand.conversion.base import (
    BODY_EXTREMITIES,
    FINGERS,
    HAND_KEYPOINTS,
    Adapter,
    BodyAdapter,
    HandAdapter,
    ParamGroup,
    Params,
    extremity_vertices,
)
from hand2hand.models.soma import (
    HAND_JOINT_NAMES,
    IDENTITIES,
    SOMA,
    SOMABody,
    SOMAHand,
    find_assets,
)

#: Identity coefficients that are fitted; the others are kept as given.
NUM_FITTED_BETAS = {"hand": 20, "body": 10}

# The keypoints of a finger are its last four joints: the fingers other than the thumb
# have one more joint, in the palm.
_HAND_KEYPOINT_JOINTS = {
    "wrist": "wrist",
    **{f"thumb{k}": name for k, name in enumerate(("thumb1", "thumb2", "thumb3", "thumb_tip"), 1)},
    **{
        f"{finger}{k}": f"{finger}{k + 1}" if k < 4 else f"{finger}_tip"
        for finger in FINGERS[1:]
        for k in (1, 2, 3, 4)
    },
}
_HAND_ORDER = [HAND_JOINT_NAMES.index(_HAND_KEYPOINT_JOINTS[name]) for name in HAND_KEYPOINTS]

# Keypoint -> SOMA joint. spine2, spine3, the collars and the hips are left out: SOMA
# places those joints elsewhere in the body than the SMPL family does.
_BODY_JOINTS = {
    "pelvis": "Hips",
    "spine1": "Spine2",
    "neck": "Neck1",
    "head": "Head",
    **{
        f"{side}_{name}": f"{side.capitalize()}{joint}"
        for side in ("left", "right")
        for name, joint in (
            ("knee", "Shin"),
            ("ankle", "Foot"),
            ("foot", "ToeBase"),
            ("shoulder", "Arm"),
            ("elbow", "ForeArm"),
            ("wrist", "Hand"),
            ("hand", "HandMiddle2"),
        )
    },
}
_FINGER_JOINTS = {
    f"{side}_{finger}{k}": f"{side.capitalize()}Hand{finger.capitalize()}"
    f"{k if finger == 'thumb' else k + 1}"
    for side in ("left", "right")
    for finger in FINGERS
    for k in (1, 2, 3)
}
# Joints whose vertices count as those of another joint when the extremities are found.
_MOVES_WITH = {
    "HeadEnd": "Head",
    "LeftEye": "Head",
    "RightEye": "Head",
    "LeftToeEnd": "LeftToeBase",
    "RightToeEnd": "RightToeBase",
}


#: The official conversion of ``soma``: ``"soma"`` inverts the pose from the surface
#: (analytical solve, then Gauss-Newton steps); ``"soma-analytic"`` stops after the
#: analytical solve.
OFFICIAL_METHODS = ("soma", "soma-analytic")


@functools.lru_cache(maxsize=4)
def _official_layer(part: str, side: str | None, identity: str, path: str, gender: str | None):
    """The layer as ``soma`` builds it by default (single precision, Warp skinning), with
    the identity of another model. Kept between calls: it takes seconds to build."""
    import soma

    common = {
        "data_root": find_assets(),
        "device": "cpu",
        "identity_model_type": identity,
        "correctives_model_path": None,
    }
    if part == "hand":
        return soma.SOMAHandLayer(
            hand_type=side, identity_model_kwargs={"model_path": path}, **common
        )
    return soma.SOMALayer(identity_model_kwargs={"model_path": path, "gender": gender}, **common)


@functools.lru_cache(maxsize=4)
def _model_with_identity(part, side, identity: str, path: str, gender, model_dir) -> SOMA:
    """The SOMA model with the identity of another model (kept between calls)."""
    options = {"side": side} if part == "hand" else {"part": "body", "gender": gender}
    return SOMA(model_dir=model_dir, identity=identity, identity_path=path, **options)


@functools.lru_cache(maxsize=2)
def _mano_inversion(side: str, path: str):
    """What the official conversion to MANO needs (as ``tools/hand/soma2mano.py`` of
    SOMA-X does it): the MANO rig as a layer of ``soma``, and the map from the vertices of
    the SOMA hand to those of MANO."""
    import soma.hand.mano as soma_mano
    import torch
    import trimesh
    from soma.geometry.barycentric_interp import BarycentricInterpolator

    assets = find_assets()
    # The layer looks for the MANO file among the assets of SOMA: point it to ours.
    loader = soma_mano.load_mano_pkl
    soma_mano.load_mano_pkl = functools.partial(loader, model_path=path)
    try:
        layer = soma_mano.MANOLayer(assets, hand_type=side, device="cpu")
    finally:
        soma_mano.load_mano_pkl = loader

    def mesh(name: str):
        return trimesh.load(assets / "MANO" / name, maintain_order=True, process=False)

    wrap, base = mesh(f"SOMA_wrap_{side}.obj"), mesh(f"base_hand_{side}.obj")
    transfer = BarycentricInterpolator(
        torch.as_tensor(np.asarray(wrap.vertices), dtype=torch.float32),
        torch.as_tensor(np.asarray(wrap.faces), dtype=torch.long),
        torch.as_tensor(np.asarray(base.vertices), dtype=torch.float32),
    )
    return layer, transfer


def _rows(value: Any, size: int) -> np.ndarray:
    if value is None:
        return np.zeros((1, size))
    value = np.asarray(value, dtype=np.float64)
    value = value[None] if value.ndim == 1 else value.reshape(-1, value.shape[-1])
    if value.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {value.shape[1]}")
    return np.pad(value, ((0, 0), (0, size - value.shape[1])))


class _SomaPart:
    """What the hand and the body share: the parameters and how the layer is called."""

    model_name = "soma"
    fit_backend = "torch"  # the model computes with torch anyway: exact derivatives
    model: SOMA

    def _init_groups(
        self, model: SOMA, pose_prior: float, shape_prior_keypoints: float | None = None
    ) -> None:
        self.model = model
        self._pose = model.pose_name
        self._fitted_betas = min(NUM_FITTED_BETAS[model.part], model.num_betas)
        self.groups = (
            ParamGroup("global_orient", 3, "global", axis_angle=True),
            ParamGroup("transl", 3, "global"),
            ParamGroup(self._pose, model.pose_size, "pose", prior=pose_prior, axis_angle=True),
            ParamGroup(
                "betas",
                self._fitted_betas,
                "shape",
                prior=1e-3,
                prior_keypoints=shape_prior_keypoints,
            ),
        )

    def from_model_params(
        self,
        betas: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        bone_scales: Any = None,
        **pose: Any,
    ) -> Params:
        unknown = set(pose) - {self._pose}
        if unknown:
            raise TypeError(f"Unexpected arguments for SOMA: {sorted(unknown)}")
        model = self.model
        betas = _rows(betas, model.num_betas)
        x = {
            "global_orient": _rows(global_orient, 3),
            "transl": _rows(transl, 3),
            self._pose: _rows(pose.get(self._pose), model.pose_size),
            "betas": betas[:, : self._fitted_betas],
            "betas_rest": betas[:, self._fitted_betas :],
        }
        if bone_scales is not None:
            x["bone_scales"] = np.asarray(bone_scales, dtype=np.float64).reshape(
                -1, model.num_bone_scales
            )
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        out = {name: np.array(x[name]) for name in ("global_orient", "transl", self._pose)}
        out["betas"] = np.concatenate((x["betas"], x["betas_rest"]), axis=1)
        if "bone_scales" in x:
            out["bone_scales"] = np.array(x["bone_scales"])
        return out

    def _evaluate(self, x: Params, vertices: bool, index: Any = None) -> tuple[Any, Any]:
        betas, rest = x["betas"], x["betas_rest"]
        if rest.shape[1]:
            if isinstance(betas, np.ndarray):
                betas = np.concatenate((betas, rest), axis=1)
            else:
                import torch

                betas = torch.cat((betas, rest), dim=1)
        return self.model.evaluate(
            betas,
            x[self._pose],
            x["global_orient"],
            x["transl"],
            x.get("bone_scales"),
            vertices=vertices,
            index=index,
        )

    @property
    def surface_faces(self) -> np.ndarray:
        return self.model.faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        return self._evaluate(x, True, None if index is None else np.asarray(index))[1]

    # --- the official conversion ------------------------------------------------------

    methods = OFFICIAL_METHODS

    @classmethod
    def methods_from(cls, source: str) -> tuple[str, ...]:
        """The official conversion starts from a model that SOMA can take its identity
        from: MANO for a hand, SMPL or SMPL-X for a body."""
        usable = source != "soma" and source in IDENTITIES[cls.part]
        return OFFICIAL_METHODS if usable else ()

    @classmethod
    def convert_from(
        cls, source: Adapter, sx: Params, method: str, model_dir: Any = None
    ) -> tuple[Adapter, Params]:
        """Convert with ``soma`` itself: SOMA takes the identity of the source model as it
        is (its betas), and the pose is inverted from the posed surface of the source
        (``soma.fitting.PoseInversion``).

        Returns the adapter of the SOMA model with that identity, and its parameters.
        """
        import torch
        from soma.fitting import PoseInversion
        from soma.geometry.rig_utils import remove_joint_orient_local

        part = cls.part
        identity = source.model_name
        if method not in cls.methods_from(identity):
            others = [name for name in IDENTITIES[part] if name != "soma"]
            raise ValueError(
                f"method={method!r} converts a {part} to SOMA from {', '.join(others)} only "
                f"(not from {identity}). Use method='fit'."
            )
        rest = sx.get("betas_rest")
        if rest is not None and rest.shape[1] and np.any(rest != 0):
            raise ValueError(f"method={method!r} takes the first {sx['betas'].shape[1]} betas")
        path = str(source.model.path)
        gender = getattr(source.model, "gender", None)
        model = _model_with_identity(part, source.side, identity, path, gender, model_dir)
        layer = _official_layer(part, source.side, identity, path, gender)

        betas = np.asarray(sx["betas"], dtype=np.float64)[:, : model.num_betas]
        vertices = torch.as_tensor(np.asarray(source.surface_vertices(sx)), dtype=torch.float32)
        batch = vertices.shape[0]
        rotations = np.zeros((batch, model.pose_size // 3 + 1, 3, 3))
        translation = np.zeros((batch, 3))
        inversion = PoseInversion(layer, low_lod=False)
        if part == "hand":
            orient = (layer._t_pose_orient, layer._t_pose_orient_parent_T)
        else:
            orient = layer.public_joint_orient()
        options = {"lie_iters": 0} if method == "soma-analytic" else {}
        # One identity at a time: the frames of an identity are inverted together.
        distinct, inverse = np.unique(betas, axis=0, return_inverse=True)
        for i, row in enumerate(distinct):
            frames = np.nonzero(inverse.reshape(-1) == i)[0]
            with torch.no_grad():
                inversion.prepare_identity(torch.as_tensor(row[None], dtype=torch.float32))
            result = inversion.fit(vertices[frames], **options)
            with torch.no_grad():
                found = result["rotations"]
                if part == "body":
                    found = layer.to_public_rotations(found)
                relative = remove_joint_orient_local(found, *orient)
            if part == "body":
                relative = relative[:, 1:]  # without the virtual root
            rotations[frames] = relative.double().cpu().numpy()
            translation[frames] = result["root_translation"].double().cpu().numpy()
        vectors = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_rotvec()
        vectors = vectors.reshape(batch, -1)
        target = cls(model)
        target.model_dir, target.given_model = model_dir, model
        x = target.from_model_params(
            betas=betas,
            global_orient=vectors[:, :3],
            transl=translation,
            **{model.pose_name: vectors[:, 3:]},
        )
        return target, x


class SomaHand(_SomaPart, HandAdapter):
    """SOMA-X hand: 24 finger joints posed relative to the flat hand, 20 identity
    coefficients. The bone-length scales are kept as given and not fitted."""

    def __init__(self, model: SOMAHand, side: str | None = None) -> None:
        if not isinstance(model, SOMAHand):
            raise ValueError("The hand of SOMA needs a hand model: SOMA(side=...)")
        if side is not None and side != model.side:
            raise ValueError(f"The SOMA model is a {model.side} hand, but side={side!r}")
        self._init_groups(model, pose_prior=1e-3, shape_prior_keypoints=1e-2)
        self.side = model.side
        self._wrist_frame = np.array(model.wrist_frame)

    @classmethod
    def load_model(cls, side: str, model_dir: Any = None, **options: Any) -> SOMA:
        return SOMA(side=side, model_dir=model_dir, **options)

    def keypoints(self, x: Params) -> np.ndarray:
        return self._evaluate(x, vertices=False)[0][:, _HAND_ORDER]

    # --- the official conversion to MANO ----------------------------------------------

    @classmethod
    def methods_to(cls, target: str) -> tuple[str, ...]:
        return OFFICIAL_METHODS if target == "mano" else ()

    def convert_to(
        self, target: str, sx: Params, method: str, model_dir: Any = None
    ) -> tuple[Adapter, Params]:
        """Convert to MANO as ``soma`` does: the posed SOMA surface is carried over to
        the vertices of MANO, and the pose of MANO is inverted from them.

        The betas are those of the SOMA hand when it has the identity of MANO
        (``SOMA(identity="mano")``); otherwise they are fitted once to the rest shape.
        """
        import torch
        from soma.fitting import PoseInversion

        from hand2hand.conversion import get_adapter

        if method not in self.methods_to(target):
            raise ValueError(f"SOMA has no conversion method {method!r} to {target}")
        mano = get_adapter(target, self.side, model_dir)
        layer, transfer = _mano_inversion(self.side, str(mano.model.path))
        with torch.no_grad():
            points = transfer(torch.as_tensor(self.surface_vertices(sx), dtype=torch.float32))
        batch = points.shape[0]
        x = mano.default_params(batch)

        identity = [k for k in sx if k not in ("global_orient", "transl", self._pose)]
        rows = np.concatenate([np.asarray(sx[k], dtype=np.float64) for k in identity], axis=1)
        distinct, inverse = np.unique(rows, axis=0, return_inverse=True)
        inversion = PoseInversion(layer, low_lod=False)
        options = {"lie_iters": 0} if method == "soma-analytic" else {"lie_iters": 10}
        for i in range(len(distinct)):
            frames = np.nonzero(inverse.reshape(-1) == i)[0]
            first = {k: np.asarray(v)[frames[:1]] for k, v in sx.items()}
            betas = self._mano_betas(mano, first, transfer)
            with torch.no_grad():
                inversion.prepare_identity(torch.as_tensor(betas, dtype=torch.float32))
            found = inversion.fit(
                points[frames], body_iters=0, finger_iters=0, full_iters=3, **options
            )
            matrices = found["rotations"].detach().double().cpu().numpy().reshape(-1, 3, 3)
            vectors = Rotation.from_matrix(matrices).as_rotvec().reshape(len(frames), -1)
            x["betas"][frames] = betas
            x["global_orient"][frames] = vectors[:, :3]
            x["hand_pose"][frames] = vectors[:, 3:]
        # The translation that puts MANO on the carried-over surface.
        x["transl"] = (points.double().numpy() - mano.surface_vertices(x)).mean(axis=1)
        return mano, x

    def _mano_betas(self, mano: Adapter, sx: Params, transfer: Any) -> np.ndarray:
        """``(1, 10)`` betas of MANO for the identity of the frame ``sx``."""
        if self.model.identity == "mano":
            return np.asarray(sx["betas"], dtype=np.float64)[
                :, : mano.default_params(1)["betas"].shape[1]
            ]
        import torch
        from scipy.optimize import least_squares

        rest = {k: np.zeros_like(v) if k in ("global_orient", "transl", self._pose) else v
                for k, v in sx.items()}  # fmt: skip
        key = b"".join(np.ascontiguousarray(rest[k]).tobytes() for k in sorted(rest))
        cache = self.__dict__.setdefault("_mano_betas_cache", {})
        if key not in cache:
            # The rest pose of SOMA is not that of MANO: fit the pose along with the shape.
            with torch.no_grad():
                wanted = transfer(torch.as_tensor(self.surface_vertices(rest), dtype=torch.float32))
            wanted = wanted[0].double().numpy()
            groups = mano.groups
            start = mano.default_params(1)
            start["transl"] = (wanted - mano.surface_vertices(start)[0]).mean(axis=0)[None]
            shape = slice(sum(g.size for g in groups[:-1]), None)  # the betas come last

            def unpack(values: np.ndarray) -> Params:
                bounds = np.cumsum([0] + [g.size for g in groups])
                return {g.name: values[None, a:b] for g, a, b in zip(groups, bounds, bounds[1:])}

            def residuals(values: np.ndarray) -> np.ndarray:
                error = mano.surface_vertices(unpack(values))[0] - wanted
                return np.concatenate((error.ravel(), 1e-3 * values[shape]))

            solution = least_squares(residuals, np.concatenate([start[g.name][0] for g in groups]))
            cache[key] = unpack(solution.x)["betas"].copy()
        return cache[key]

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # The hand turns about the wrist by ``F.T @ R @ F`` for the rotation ``R`` of
        # ``global_orient`` and the wrist frame ``F`` of the model.
        frame = self._wrist_frame
        wrist = self.keypoints(x)[:, 0] - x["transl"]
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(
            frame @ rotation @ frame.T @ current
        ).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, wrist + x["transl"]) + translation - wrist
        return out


class SomaBody(_SomaPart, BodyAdapter):
    """SOMA-X body: 76 joints after the hips (fingers and face included), posed relative
    to the T-pose. The first ten identity coefficients are fitted; the others and the
    bone-length scales are kept as given."""

    has_fingers = True

    def __init__(self, model: SOMABody, side: str | None = None) -> None:
        if not isinstance(model, SOMABody):
            raise ValueError('The body of SOMA needs a body model: SOMA(part="body")')
        self._init_groups(model, pose_prior=1e-3)
        names = model.joint_names
        joints = {**_BODY_JOINTS, **_FINGER_JOINTS}
        self._joints = np.array([names.index(joint) for joint in joints.values()])

        # Points on the surface, found in the rest pose.
        rest = model()
        dominant = model.dominant_joint.copy()
        for joint, other in _MOVES_WITH.items():
            dominant[dominant == names.index(joint)] = names.index(other)
        landmarks = {
            name: (names.index(joint), rest.joints[0, names.index(joint)].copy())
            for name, joint in _BODY_JOINTS.items()
        }
        extremities = extremity_vertices(rest.vertices[0], dominant, landmarks)
        self._extremities = np.array([extremities[n] for n in BODY_EXTREMITIES])
        self.keypoint_names = tuple(joints) + BODY_EXTREMITIES

    @classmethod
    def load_model(cls, side: str | None = None, model_dir: Any = None, **options: Any) -> SOMA:
        return SOMA(part="body", model_dir=model_dir, **options)

    def keypoints(self, x: Params) -> np.ndarray:
        joints, surface = self._evaluate(x, True, self._extremities)
        if isinstance(joints, np.ndarray):
            return np.concatenate((joints[:, self._joints], surface), axis=1)
        import torch

        return torch.cat((joints[:, self._joints], surface), dim=1)

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient turns the body about the hips.
        hips = self.keypoints(x)[:, 0] - x["transl"]
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = np.einsum("bij,bj->bi", rotation, hips + x["transl"]) + translation - hips
        return out
