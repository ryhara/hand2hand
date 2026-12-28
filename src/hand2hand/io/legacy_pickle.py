"""Loader for legacy (Python 2 / chumpy) model pickles without importing chumpy.

Only an allowlist of globals can be resolved, so loading a pickle cannot execute
arbitrary code. chumpy objects are replaced by lightweight stand-ins that are
resolved to plain numpy arrays. Pickled torch tensors become numpy arrays as well
(without importing torch).
"""

from __future__ import annotations

import codecs
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse

from hand2hand.io.torch_pickle import TORCH_GLOBALS


class _ChumpyStub:
    """Stand-in for chumpy classes: records the pickled state only."""

    chumpy_class = ""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.state: dict[str, Any] = {}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.state = state


def _chumpy_stub(name: str) -> type:
    return type(name, (_ChumpyStub,), {"chumpy_class": name})


def _numpy_reconstruct() -> Any:
    try:
        from numpy._core.multiarray import _reconstruct  # numpy >= 2
    except ImportError:  # pragma: no cover - numpy < 2
        from numpy.core.multiarray import _reconstruct
    return _reconstruct


def _numpy_frombuffer() -> Any:
    try:
        from numpy._core.numeric import _frombuffer  # numpy >= 2
    except ImportError:  # pragma: no cover - numpy < 2
        from numpy.core.numeric import _frombuffer
    return _frombuffer


_SPARSE_CLASSES = (scipy.sparse.csc_matrix, scipy.sparse.csr_matrix, scipy.sparse.coo_matrix)


def _safe_reconstructor(cls: type, base: type, state: Any) -> Any:
    """``copy_reg._reconstructor`` (protocol 0 pickles), limited to the allowed classes."""
    allowed = isinstance(cls, type) and (issubclass(cls, _ChumpyStub) or cls in _SPARSE_CLASSES)
    if not allowed or base is not object or state is not None:
        raise pickle.UnpicklingError(f"Refusing to reconstruct {cls!r} from {base!r}")
    return object.__new__(cls)


_ALLOWED = {
    ("copy_reg", "_reconstructor"): lambda: _safe_reconstructor,
    ("copyreg", "_reconstructor"): lambda: _safe_reconstructor,
    ("__builtin__", "object"): lambda: object,
    ("builtins", "object"): lambda: object,
    ("numpy", "ndarray"): lambda: np.ndarray,
    ("numpy", "dtype"): lambda: np.dtype,
    # An array of trimesh (a subclass of ndarray that tracks changes): read as a plain array.
    ("trimesh.caching", "TrackedArray"): lambda: np.ndarray,
    ("numpy.core.multiarray", "_reconstruct"): _numpy_reconstruct,
    ("numpy._core.multiarray", "_reconstruct"): _numpy_reconstruct,
    ("scipy.sparse.csc", "csc_matrix"): lambda: scipy.sparse.csc_matrix,
    ("scipy.sparse._csc", "csc_matrix"): lambda: scipy.sparse.csc_matrix,
    ("scipy.sparse.csr", "csr_matrix"): lambda: scipy.sparse.csr_matrix,
    ("scipy.sparse._csr", "csr_matrix"): lambda: scipy.sparse.csr_matrix,
    ("scipy.sparse.coo", "coo_matrix"): lambda: scipy.sparse.coo_matrix,
    ("scipy.sparse._coo", "coo_matrix"): lambda: scipy.sparse.coo_matrix,
    ("_codecs", "encode"): lambda: codecs.encode,
    ("numpy._core.numeric", "_frombuffer"): lambda: _numpy_frombuffer(),
    ("numpy.core.numeric", "_frombuffer"): lambda: _numpy_frombuffer(),
    ("__builtin__", "set"): lambda: set,
    ("builtins", "set"): lambda: set,
    **TORCH_GLOBALS,
}


class _RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("chumpy"):
            return _chumpy_stub(name)
        factory = _ALLOWED.get((module, name))
        if factory is None:
            raise pickle.UnpicklingError(f"Refusing to load global '{module}.{name}'")
        return factory()


def _resolve_chumpy(obj: Any) -> Any:
    if not isinstance(obj, _ChumpyStub):
        return obj
    state = obj.state
    if obj.chumpy_class == "Ch":
        return np.asarray(state["x"])
    if obj.chumpy_class == "Select":
        base = np.asarray(_resolve_chumpy(state["a"]))
        out = base.ravel()[np.asarray(state["idxs"])]
        shape = state.get("preferred_shape")
        return out.reshape(shape) if shape is not None else out
    if "x" in state:
        return np.asarray(state["x"])
    raise pickle.UnpicklingError(f"Unsupported chumpy object '{obj.chumpy_class}'")


def load_legacy_object(path: str | Path) -> Any:
    """Load a pickle of whatever type (a list, say) with the same restrictions."""
    with open(path, "rb") as f:
        return _RestrictedUnpickler(f, encoding="latin1").load()


def load_legacy_npy(path: str | Path) -> Any:
    """Load the Python object saved in a ``.npy`` file (``np.save`` of a dict, say) with the
    same restrictions, instead of ``np.load(..., allow_pickle=True)``."""
    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f)
        read = {
            (1, 0): np.lib.format.read_array_header_1_0,
            (2, 0): np.lib.format.read_array_header_2_0,
        }.get(version)
        if read is None:
            raise ValueError(f"Unsupported version of the npy format in {path}: {version}")
        shape, _, dtype = read(f)
        if shape != () or not dtype.hasobject:
            raise ValueError(f"{path} does not hold a single Python object")
        return _RestrictedUnpickler(f, encoding="latin1").load().item()


def load_legacy_pickle(path: str | Path) -> dict[str, Any]:
    """Load a model pickle and return a dict whose chumpy values are numpy arrays."""
    data = load_legacy_object(path)
    if not isinstance(data, dict):
        raise pickle.UnpicklingError(f"Expected a dict in {path}, got {type(data).__name__}")
    return {key: _resolve_chumpy(value) for key, value in data.items()}
