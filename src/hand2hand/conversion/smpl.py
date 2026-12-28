"""SMPL body adapter for conversion, and the base of the adapters of its family.

The fitted parameters are the pelvis rotation and the translation (global), the body
pose and, where the model has them, the finger poses, the jaw and the expression (pose),
and the first ten betas (shape). The eyes are kept as given.

SMPL, SMPL+H and SMPL-X share their skeleton, so a conversion between them starts from
the source pose. If the official transfer files of SMPL-X are found in the model
directory (``model_transfer/<src>2<dst>_deftrafo_setup.pkl``), the surfaces are fitted
vertex to vertex with them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse
from scipy.spatial.transform import Rotation

from hand2hand.backend import backend_of
from hand2hand.conversion.base import (
    BODY_EXTREMITIES,
    BODY_FINGER_JOINTS,
    BODY_JOINTS,
    Adapter,
    BodyAdapter,
    ParamGroup,
    Params,
    Penalty,
    extremity_vertices,
    rotations_to_axis_angle,
)
from hand2hand.geometry import (
    axis_angle_to_matrix,
    check_pose_format,
    forward_kinematics,
    linear_blend_skinning,
)
from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.models.smpl import GENDERS, NUM_BETAS, SMPL, SMPLFamily
from hand2hand.paths import resolve_model_dir

_TRANSFER_DIRS = ("model_transfer", "transfer_data", "")
_MASK_FILE = "smplx_mask_ids.npy"  # vertices of SMPL-X that SMPL / SMPL+H also have


def _rows(value: Any, size: int) -> np.ndarray:
    if value is None:
        return np.zeros((1, size))
    value = np.asarray(value, dtype=np.float64)
    value = value.reshape(-1, value.shape[-1])
    if value.shape[1] > size:
        raise ValueError(f"Expected at most {size} values, got {value.shape[1]}")
    return np.pad(value, ((0, 0), (0, size - value.shape[1])))


#: Weight of the prior on the twist of each body joint about its bone: a twist of one
#: radian costs as much as a keypoint error of this many metres. Keypoints and a surface
#: that is nearly round about the bone (the neck, the trunk, the limbs) barely depend on
#: the twist, so without it a fit turns one joint and the next one back.
TWIST_PRIOR = 0.02

#: Weight of the prior on the difference between the rotations of two successive joints
#: of the spine, and of the prior on the collars: a source that places its trunk joints
#: elsewhere gives no keypoints for them (only the neck and the shoulders), and the
#: surface of the trunk hardly tells one joint from the next, so without it a fit bends
#: one joint of the spine and the next one back, and lifts one collar to make up for it.
#: A spine that bends evenly costs nothing.
SPINE_PRIOR = 0.02
COLLAR_PRIOR = 0.01
_SPINE = ("spine1", "spine2", "spine3")
_COLLARS = ("left_collar", "right_collar")


class SmplBody(BodyAdapter):
    """SMPL. Subclasses describe the other models of the family with the class attributes."""

    model_name = "smpl"
    model_class: type[SMPLFamily] = SMPL
    #: Pose arguments of ``forward`` after ``global_orient``, in joint order: (name, size).
    pose_parts: tuple[tuple[str, int], ...] = (("body_pose", 69),)
    #: Joints that stand for the keypoints ``left_hand`` / ``right_hand``.
    hand_joints = ("left_hand", "right_hand")
    #: Pose arguments other than ``body_pose`` that are fitted.
    fitted_pose_parts: tuple[str, ...] = ()
    #: Arguments of ``forward`` that only change which joints it returns.
    output_options: tuple[str, ...] = ("extra_joints",)

    def __init__(self, model: SMPLFamily, side: str | None = None) -> None:
        self.model = model
        names = model.joint_names
        body_size = dict(self.pose_parts)["body_pose"]
        penalties = {
            "twist": Penalty(TWIST_PRIOR, self._twist_penalty(model, 1, body_size)),
            "spine": Penalty(SPINE_PRIOR, self._spine_penalty(names, body_size)),
            "collar": Penalty(COLLAR_PRIOR, self._collar_penalty(names, body_size)),
        }
        self.groups = (
            ParamGroup("global_orient", 3, "global", axis_angle=True),
            ParamGroup("transl", 3, "global"),
            ParamGroup(
                "body_pose", body_size, "pose", prior=1e-3, penalties=penalties, axis_angle=True
            ),
            *(
                self._pose_group(model, name)
                for name, _ in self.pose_parts
                if name in self.fitted_pose_parts
            ),
            *self._extra_groups(),
            ParamGroup("betas", NUM_BETAS, "shape", prior=1e-3),
        )
        self._shapedirs = model.shapedirs[..., :NUM_BETAS]
        self._joint_template = model.J_regressor @ model.v_template
        self._joint_shapedirs = np.einsum("jv,vcl->jcl", model.J_regressor, self._shapedirs)

        rest = self._joint_template
        landmarks = {n: (names.index(n), rest[names.index(n)].copy()) for n in names}
        extremities = extremity_vertices(model.v_template, model.weights.argmax(axis=1), landmarks)
        fingers = BODY_FINGER_JOINTS if self.has_fingers else ()
        joints = list(BODY_JOINTS[:-2]) + list(self.hand_joints) + list(fingers)
        self._joint_index = np.array([names.index(n) for n in joints])
        self._extremities = np.array([extremities[n] for n in BODY_EXTREMITIES])
        self.keypoint_names = BODY_JOINTS + fingers + BODY_EXTREMITIES

        beyond = np.zeros(len(names), dtype=bool)
        wrists = (names.index("left_wrist"), names.index("right_wrist"))
        for j, parent in enumerate(model.parents):  # parents come before their children
            beyond[j] = parent in wrists or (parent >= 0 and beyond[parent])
        self._beyond_wrist = beyond[model.weights.argmax(axis=1)]

    def _pose_group(self, model: SMPLFamily, name: str) -> ParamGroup:
        """The group of a fitted pose argument other than ``body_pose``: the fingers of a
        hand (with the prior on their twist, as for a hand model), or the jaw."""
        size = dict(self.pose_parts)[name]
        if not name.endswith("_hand_pose"):
            return ParamGroup(
                name, size, "pose", prior=3e-3, facial=name == "jaw_pose", axis_angle=True
            )
        before = [part for part, _ in self.pose_parts]
        first = 1 + sum(s for _, s in self.pose_parts[: before.index(name)]) // 3
        twist = Penalty(TWIST_PRIOR, self._twist_penalty(model, first, size))
        return ParamGroup(
            name,
            size,
            "pose",
            prior=3e-3,
            penalties={"twist": twist},
            fingers=True,
            axis_angle=True,
        )

    @staticmethod
    def _twist_penalty(model: SMPLFamily, first: int, size: int) -> np.ndarray:
        """``(size / 3, size)``: for each of the ``size / 3`` joints from ``first`` on (the
        joints of one pose argument), the part of its axis-angle rotation that is about
        its own bone, in the template. The bone points to the next joint (the neck after
        the chest, the middle finger after a wrist), or away from the parent where the
        chain ends or branches (the head, the feet, the last joint of a finger)."""
        names, parents = list(model.joint_names), np.asarray(model.parents)
        joints = np.asarray(model.J_regressor @ model.v_template)
        penalty = np.zeros((size // 3, size))
        for k in range(size // 3):
            j = first + k
            children = [c for c in range(len(parents)) if parents[c] == j]
            if len(children) > 1:
                children = [c for c in children if names[c] == "neck" or "middle" in names[c]]
            bone = joints[children[0]] - joints[j] if children else joints[j] - joints[parents[j]]
            penalty[k, 3 * k : 3 * k + 3] = bone / np.linalg.norm(bone)
        return penalty

    @staticmethod
    def _joint_rows(names: list[str], size: int, joint: str) -> np.ndarray:
        """``(3, size)``: picks the axis-angle rotation of a joint out of ``body_pose``."""
        start = 3 * (names.index(joint) - 1)
        return np.eye(size)[start : start + 3]

    @classmethod
    def _spine_penalty(cls, names: list[str], size: int) -> np.ndarray:
        """``(6, size)``: the differences between the axis-angle rotations of successive
        joints of the spine."""
        rows = [cls._joint_rows(names, size, joint) for joint in _SPINE]
        return np.concatenate([a - b for a, b in zip(rows, rows[1:])])

    @classmethod
    def _collar_penalty(cls, names: list[str], size: int) -> np.ndarray:
        """``(6, size)``: the axis-angle rotations of the collars."""
        return np.concatenate([cls._joint_rows(names, size, joint) for joint in _COLLARS])

    def _extra_groups(self) -> tuple[ParamGroup, ...]:
        """Fitted groups that are not pose arguments (e.g. the expression of SMPL-X)."""
        return ()

    @classmethod
    def load_model(
        cls, side: str | None = None, model_dir: Any = None, gender: str | None = None
    ) -> SMPLFamily:
        gender = gender or ("neutral" if "neutral" in getattr(cls, "genders", GENDERS) else "male")
        return cls.model_class(gender=gender, model_dir=model_dir)

    # --- parameters ----------------------------------------------------------------------

    def from_model_params(
        self,
        betas: Any = None,
        global_orient: Any = None,
        transl: Any = None,
        *,
        kid: Any = None,
        pose_format: str = "axis_angle",
        **pose: Any,
    ) -> Params:
        pose = {k: v for k, v in pose.items() if k not in self.output_options}
        unknown = set(pose) - {name for name, _ in self.pose_parts}
        if unknown:
            raise TypeError(f"Unexpected arguments for {self.model_name}: {sorted(unknown)}")
        if check_pose_format(pose_format):
            if global_orient is not None:
                global_orient = rotations_to_axis_angle(global_orient, 1, pose_format)
            pose = {
                name: rotations_to_axis_angle(value, size // 3, pose_format)
                for (name, size) in self.pose_parts
                if (value := pose.get(name)) is not None
            }
        model = self.model
        given = 0 if betas is None else np.shape(betas)[-1]
        if given > model.num_shape_components:
            raise ValueError(f"At most {model.num_shape_components} betas are supported")
        betas = _rows(betas, max(NUM_BETAS, given))
        x = {
            "global_orient": _rows(global_orient, 3),
            "transl": _rows(transl, 3),
            "betas": betas[:, :NUM_BETAS],
            # Further betas are kept as given; their effect on the rest joints is fixed.
            "betas_rest": betas[:, NUM_BETAS:],
        }
        if kid is not None:
            if model.kid_shapedir is None:
                raise ValueError("kid needs a kid template (kid_template=... when loading)")
            x["kid"] = np.asarray(kid, dtype=np.float64).reshape(-1, 1)
        for name, size in self.pose_parts:
            x[name] = _rows(pose.get(name), size)
        x = self._broadcast(x)
        x["fixed_joint_offsets"] = self._fixed_joint_offsets(x)
        return x

    def _fixed_shape(self, x: Params, index: Any = slice(None)) -> np.ndarray | float:
        """Displacement of the vertices ``index`` by the shape parameters that are not
        fitted (betas after the tenth, the kid template)."""
        model = self.model
        out = 0.0
        rest = x["betas_rest"]
        xp = backend_of(rest)
        if rest.shape[1] and bool((rest != 0).any()):
            dirs = model.shapedirs[index][:, :, NUM_BETAS : NUM_BETAS + rest.shape[1]]
            out = out + xp.einsum("vcl,bl->bvc", dirs, rest[:, : dirs.shape[-1]])
        if "kid" in x:
            out = out + x["kid"][:, :, None] * model.kid_shapedir[index]
        return out

    def _fixed_joint_offsets(self, x: Params) -> np.ndarray:
        """``(B, J, 3)`` displacement of the rest joints by :meth:`_fixed_shape`."""
        batch = x["betas"].shape[0]
        offsets = self._fixed_shape(x)
        if isinstance(offsets, float):
            return np.zeros((batch, len(self.model.parents), 3))
        return np.einsum("jv,bvc->bjc", self.model.J_regressor, offsets)

    @staticmethod
    def _broadcast(x: Params) -> Params:
        batch = max(v.shape[0] for v in x.values())
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in x.items()}

    def to_model_params(self, x: Params) -> dict[str, Any]:
        out = {"transl": np.array(x["transl"])}
        out["betas"] = np.concatenate((x["betas"], x["betas_rest"]), axis=1)
        if "kid" in x:
            out["kid"] = x["kid"][:, 0]
        # Rotations as the shortest axis-angle vectors: a fit can leave them whole turns
        # away, which is the same pose.
        for name in ["global_orient"] + [name for name, _ in self.pose_parts]:
            vectors = np.asarray(x[name], dtype=np.float64).reshape(-1, 3)
            out[name] = Rotation.from_rotvec(vectors).as_rotvec().reshape(np.shape(x[name]))
        return out

    # --- evaluation ----------------------------------------------------------------------

    def keypoints(self, x: Params) -> np.ndarray:
        joints, vertices = self._evaluate(x, self._extremities)
        return backend_of(joints).concatenate((joints[:, self._joint_index], vertices), axis=1)

    @property
    def surface_faces(self) -> np.ndarray:
        return self.model.faces

    def surface_vertices(self, x: Params, index: np.ndarray | None = None) -> np.ndarray:
        index = np.arange(self.model.num_vertices) if index is None else np.asarray(index)
        return self._evaluate(x, index)[1]

    def _shape_offsets(self, x: Params, index: np.ndarray) -> np.ndarray:
        """Displacement of the vertices ``index`` by parameters other than the betas."""
        return 0.0

    def _evaluate(self, x: Params, index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Posed joints and the vertices ``index``, as ``model.forward`` computes them."""
        model = self.model
        xp = backend_of(*x.values())
        betas = x["betas"]
        batch = betas.shape[0]
        pose = xp.concatenate([x["global_orient"]] + [x[name] for name, _ in self.pose_parts], 1)
        rot = axis_angle_to_matrix(pose.reshape(batch, -1, 3))
        rest = self._joint_template + xp.einsum("jcl,bl->bjc", self._joint_shapedirs, betas)
        rest = rest + x["fixed_joint_offsets"] + self._joint_offsets(x)
        joints, skin = forward_kinematics(rot, rest, model.parents)
        feature = (rot[:, 1:] - xp.eye(3, like=rot)).reshape(batch, -1)
        vertices = (
            model.v_template[index]
            + (betas @ self._shapedirs[index].reshape(-1, betas.shape[1]).T).reshape(batch, -1, 3)
            + self._fixed_shape(x, index)
            + self._shape_offsets(x, index)
            + (feature @ model.posedirs[index].reshape(-1, feature.shape[1]).T).reshape(
                batch, -1, 3
            )
        )
        vertices = linear_blend_skinning(vertices, model.weights[index], skin)
        transl = x["transl"][:, None]
        return joints + transl, vertices + transl

    def _joint_offsets(self, x: Params) -> np.ndarray:
        """Displacement of the rest joints by parameters other than the betas."""
        return 0.0

    def apply_rigid(self, x: Params, rotation: np.ndarray, translation: np.ndarray) -> Params:
        # global_orient rotates about the pelvis, which sits at its rest position + transl.
        pelvis = self.keypoints(x)[:, 0] - x["transl"]
        current = Rotation.from_rotvec(x["global_orient"]).as_matrix()
        out = dict(x)
        out["global_orient"] = Rotation.from_matrix(rotation @ current).as_rotvec()
        out["transl"] = (
            np.einsum("bij,bj->bi", rotation, pelvis + x["transl"]) + translation - pelvis
        )
        return out

    # --- conversions inside the family ---------------------------------------------------

    def init_from(self, x: Params, source: Adapter, sx: Params) -> Params:
        if not isinstance(source, SmplBody):
            return x
        out = dict(x)
        out["global_orient"] = np.array(sx["global_orient"])
        # The first 21 joints after the pelvis are the same in the whole family.
        shared = 63
        out["body_pose"] = np.zeros((len(sx["body_pose"]), x["body_pose"].shape[1]))
        out["body_pose"][:, :shared] = sx["body_pose"][:, :shared]
        for name in ("left_hand_pose", "right_hand_pose"):
            if name in x and name in sx:
                out[name] = np.array(sx[name])
        batch = len(out["body_pose"])
        return {k: np.repeat(v, batch, axis=0) if v.shape[0] == 1 else v for k, v in out.items()}

    def vertex_correspondence(self, source: Adapter):
        if not isinstance(source, SmplBody) or source.model_name == self.model_name:
            return None
        if np.array_equal(source.surface_faces, self.surface_faces):
            # The same mesh (SMPL and SMPL+H): the vertices correspond one to one.
            count = self.model.num_vertices
            index = np.arange(count)
            return scipy.sparse.identity(count, format="csr"), self._without_hands(index, source)
        root = resolve_model_dir(self.model_dir)
        name = f"{source.model_name}2{self.model_name}_deftrafo_setup.pkl"
        path = next((root / d / name for d in _TRANSFER_DIRS if (root / d / name).is_file()), None)
        if path is None:
            return None
        matrix = load_legacy_pickle(path)["mtx"].tocsr()
        matrix = matrix[:, : source.model.num_vertices]  # the other columns act on normals
        if matrix.shape[0] != self.model.num_vertices:
            return None
        index = np.arange(matrix.shape[0])
        mask = Path(path).with_name(_MASK_FILE)
        if self.model_name == "smplx" and mask.is_file():
            index = np.load(mask).astype(np.int64)
        return matrix, self._without_hands(index, source)

    def _without_hands(self, index: np.ndarray, source: Adapter) -> np.ndarray:
        """``index`` without the hand vertices, unless both models can pose the fingers.

        SMPL has no fingers: its hands are curled, those of the other models are flat.
        """
        if self.has_fingers and source.has_fingers:
            return index
        return index[~self._beyond_wrist[index]]
