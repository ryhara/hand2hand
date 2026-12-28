"""Common interface for all parametric models supported by hand2hand."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from hand2hand.backend import backend_of, convert_array, is_tensor


@dataclass
class ModelOutput:
    """Output of a forward pass. All models return positions in metres.

    ``vertices`` and ``joints`` are NumPy arrays, or torch tensors for a torch model.
    """

    vertices: np.ndarray  # (B, V, 3)
    joints: np.ndarray  # (B, J, 3)
    faces: np.ndarray  # (F, 3)
    # Axis-angle pose of all joints, including the mean pose where the model adds one;
    # only for models posed by axis-angle rotations, when they are given as such.
    full_pose: np.ndarray | None = None  # (B, 3 * J)


@dataclass(frozen=True)
class ModelInfo:
    """Metadata shown to users. ``url`` must point to the official model page."""

    name: str  # registry key, e.g. "mano"
    display_name: str
    url: str
    license: str
    redistributable: bool


class HandModel(ABC):
    """Base class of a model. Subclasses set ``info`` and implement ``forward``."""

    info: ClassVar[ModelInfo]
    joint_names: ClassVar[tuple[str, ...]]
    #: Whether a subclass without a conversion adapter of its own is converted with the
    #: adapter of the model that it derives from. False for a subclass whose output is
    #: no longer that model (other vertices, other joints).
    convert_as_parent: ClassVar[bool] = True

    @abstractmethod
    def forward(self, **params: np.ndarray) -> ModelOutput: ...

    def __call__(self, **params: np.ndarray) -> ModelOutput:
        return self.forward(**params)

    def output_joint_names(self, **options) -> tuple[str, ...]:
        """Names of the joints that ``forward`` returns with the given options (those
        that append joints, e.g. ``extra_joints=True``)."""
        return tuple(self.joint_names)

    def joint_indices(self, names, **options) -> list[int]:
        """Indices of the named joints in the output of ``forward(**options)``, e.g. to
        select or reorder them: ``out.joints[:, model.joint_indices(names)]``."""
        available = self.output_joint_names(**options)
        missing = [n for n in names if n not in available]
        if missing:
            raise KeyError(f"No such joints in {self.info.display_name}: {missing}")
        return [available.index(n) for n in names]

    @property
    def backend(self) -> str:
        """``"numpy"`` or ``"torch"``: the library this model computes with."""
        return backend_of(*_arrays(vars(self))).name

    def to(self, backend: str | None = None, *, device=None, dtype=None) -> HandModel:
        """A copy of the model that computes with another backend, device or precision.

        Args:
            backend: ``"numpy"`` or ``"torch"`` (needs PyTorch). Default: unchanged.
            device: torch device, e.g. ``"cuda"``.
            dtype: floating-point type. Default: unchanged for NumPy, torch's default
                (float32) for torch.

        A torch model takes and returns tensors, and its forward pass is differentiable.
        """
        backend = backend or self.backend
        model = copy.copy(self)
        for name, value in vars(self).items():
            setattr(model, name, _convert(value, backend, device, dtype))
        return model


def _is_float_array(value) -> bool:
    if is_tensor(value):
        return value.is_floating_point()
    return isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating)


def _arrays(values: dict):
    for value in values.values():
        if isinstance(value, dict):
            yield from _arrays(value)
        else:
            yield value


def _convert(value, backend: str, device, dtype):
    """Floating-point arrays (also inside dicts) in the given backend; the rest as it is."""
    if isinstance(value, dict):
        return {k: _convert(v, backend, device, dtype) for k, v in value.items()}
    if isinstance(value, np.memmap):  # large arrays stay on disk; models convert them
        return value
    if _is_float_array(value):
        return convert_array(value, backend, device, dtype)
    return value
