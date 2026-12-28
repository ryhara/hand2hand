"""Array backends: the models compute with NumPy or, optionally, PyTorch.

The forward passes are written once against the small interface below. A model computes
with the library of its own arrays: NumPy arrays by default, torch tensors after
``model.to("torch")``. torch is only imported when it is asked for.
"""

from __future__ import annotations

from typing import Any

import numpy as np

BACKENDS = ("numpy", "torch")


def is_tensor(x: Any) -> bool:
    """Whether ``x`` is a torch tensor (without importing torch)."""
    return type(x).__module__.split(".")[0] == "torch"


class _Numpy:
    name = "numpy"

    einsum = staticmethod(np.einsum)
    where = staticmethod(np.where)
    sin = staticmethod(np.sin)
    cos = staticmethod(np.cos)
    arctan2 = staticmethod(np.arctan2)
    exp = staticmethod(np.exp)
    sqrt = staticmethod(np.sqrt)
    cross = staticmethod(np.cross)
    maximum = staticmethod(np.maximum)
    broadcast_to = staticmethod(np.broadcast_to)

    @staticmethod
    def asarray(x, like=None):
        """``x`` as a floating-point array (of the type of ``like``, if given)."""
        dtype = like.dtype if like is not None else None
        if dtype is None and not np.issubdtype(np.asarray(x).dtype, np.floating):
            dtype = np.float64
        return np.asarray(x, dtype=dtype)

    @staticmethod
    def zeros(shape, like):
        return np.zeros(shape, dtype=like.dtype)

    @staticmethod
    def eye(n, like):
        return np.eye(n, dtype=like.dtype)

    @staticmethod
    def concatenate(arrays, axis=0):
        return np.concatenate(list(arrays), axis=axis)

    @staticmethod
    def stack(arrays, axis=0):
        return np.stack(list(arrays), axis=axis)

    @staticmethod
    def sum(x, axis=None, keepdims=False):
        return np.sum(x, axis=axis, keepdims=keepdims)

    @staticmethod
    def index_add(size, index, values):
        """``(B, size)`` array ``out`` with ``out[:, index[k]] += values[:, k]``."""
        out = np.zeros((values.shape[0], size), dtype=values.dtype)
        np.add.at(out.T, index, values.T)
        return out

    @staticmethod
    def to_numpy(x):
        return np.asarray(x)


class _Torch:
    name = "torch"

    def __init__(self) -> None:
        import torch

        self.torch = torch
        self.einsum = torch.einsum
        self.where = torch.where
        self.sin = torch.sin
        self.cos = torch.cos
        self.arctan2 = torch.arctan2
        self.exp = torch.exp
        self.sqrt = torch.sqrt
        self.maximum = torch.maximum
        self.broadcast_to = torch.broadcast_to

    def asarray(self, x, like=None):
        torch = self.torch
        if like is not None:
            return torch.as_tensor(x, dtype=like.dtype, device=like.device)
        x = torch.as_tensor(x)
        return x if x.is_floating_point() else x.to(torch.get_default_dtype())

    def zeros(self, shape, like):
        return self.torch.zeros(shape, dtype=like.dtype, device=like.device)

    def eye(self, n, like):
        return self.torch.eye(n, dtype=like.dtype, device=like.device)

    def concatenate(self, arrays, axis=0):
        return self.torch.cat(list(arrays), dim=axis)

    def stack(self, arrays, axis=0):
        return self.torch.stack(list(arrays), dim=axis)

    def sum(self, x, axis=None, keepdims=False):
        if axis is None:
            return x.sum()
        return x.sum(dim=axis, keepdim=keepdims)

    def cross(self, a, b):
        a, b = self.torch.broadcast_tensors(a, b)
        return self.torch.linalg.cross(a, b, dim=-1)

    def index_add(self, size, index, values):
        out = self.torch.zeros((values.shape[0], size), dtype=values.dtype, device=values.device)
        index = self.torch.as_tensor(index, device=values.device)
        return out.index_add(1, index, values)

    def to_numpy(self, x):
        return x.detach().cpu().numpy()


_numpy = _Numpy()
_torch: _Torch | None = None


def get_backend(name: str):
    """The backend called ``name`` (``"numpy"`` or ``"torch"``)."""
    global _torch
    if name == "numpy":
        return _numpy
    if name == "torch":
        if _torch is None:
            try:
                _torch = _Torch()
            except ImportError as err:
                raise ImportError(
                    "The torch backend needs PyTorch: pip install 'hand2hand[torch]'"
                ) from err
        return _torch
    raise ValueError(f"backend must be one of {BACKENDS}, got {name!r}")


def backend_of(*arrays: Any):
    """The backend of the given arrays: torch if any of them is a tensor, else NumPy."""
    return get_backend("torch") if any(is_tensor(a) for a in arrays) else _numpy


def convert_array(x: Any, backend: str, device: Any = None, dtype: Any = None) -> Any:
    """A floating-point array or tensor in the given backend.

    ``dtype`` defaults to torch's default (float32) for torch, and to the array's own for NumPy.
    """
    if backend == "torch":
        torch = get_backend("torch").torch
        if not is_tensor(x):
            x = np.ascontiguousarray(x)
        return torch.as_tensor(x).to(device=device, dtype=dtype or torch.get_default_dtype())
    if is_tensor(x):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype or x.dtype)
