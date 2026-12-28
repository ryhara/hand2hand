"""Reader for files written by ``torch.save``, without importing torch.

Tensors become NumPy arrays. Both layouts are read: the zip archive (the default since
PyTorch 1.6; ``.pt`` / ``.pth``) and the older stream of pickles followed by the raw
storages. Only an allowlist of globals can be resolved, so loading a file cannot execute
arbitrary code.
"""

from __future__ import annotations

import collections
import io
import pickle
import struct
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

_LEGACY_MAGIC = 0x1950A86A20F9469CFC6C

_STORAGE_DTYPES = {
    "DoubleStorage": "<f8",
    "FloatStorage": "<f4",
    "HalfStorage": "<f2",
    "LongStorage": "<i8",
    "IntStorage": "<i4",
    "ShortStorage": "<i2",
    "CharStorage": "i1",
    "ByteStorage": "u1",
    "BoolStorage": "?",
}


class _Storage:
    """A flat buffer of one type. ``data`` is filled once the bytes have been read."""

    def __init__(self, dtype: np.dtype, size: int) -> None:
        self.dtype = dtype
        self.size = size
        self.data: np.ndarray | None = None


class _Tensor:
    """A view of a storage whose bytes have not been read yet."""

    def __init__(self, storage: _Storage, offset: int, shape: tuple, strides: tuple) -> None:
        self.storage, self.offset, self.shape, self.strides = storage, offset, shape, strides

    def array(self) -> np.ndarray:
        data = self.storage.data
        if data is None:
            raise pickle.UnpicklingError("A tensor refers to a storage that is not in the file")
        shape = tuple(int(n) for n in self.shape)
        strides = tuple(int(s) for s in self.strides)
        offset = int(self.offset)
        if len(shape) != len(strides) or offset < 0 or any(n < 0 for n in shape + strides):
            raise pickle.UnpicklingError("Invalid tensor layout")
        if 0 in shape:
            return np.zeros(shape, dtype=data.dtype)
        last = offset + sum((n - 1) * s for n, s in zip(shape, strides))
        if last >= data.shape[0]:
            raise pickle.UnpicklingError("A tensor extends past the end of its storage")
        item = data.dtype.itemsize
        view = np.lib.stride_tricks.as_strided(
            data[offset:], shape=shape, strides=tuple(s * item for s in strides), writeable=False
        )
        if isinstance(data, np.memmap):
            # A large tensor stays on disk: its bytes are read when they are used.
            contiguous = tuple(int(np.prod(shape[k + 1 :])) for k in range(len(shape)))
            if strides != contiguous:
                return np.array(view)
            return data[offset : offset + int(np.prod(shape))].reshape(shape)
        return np.array(view)  # an own, contiguous copy


def _rebuild_tensor(storage: Any, offset: int, shape: tuple, strides: tuple, *_: Any) -> Any:
    if not isinstance(storage, _Storage):
        raise pickle.UnpicklingError("A tensor must be built from a storage")
    tensor = _Tensor(storage, offset, tuple(shape), tuple(strides))
    return tensor if storage.data is None else tensor.array()


def _rebuild_parameter(data: Any, *_: Any) -> Any:
    return data


#: Globals of a ``torch.save`` pickle that are understood, as ``(module, name) -> factory``.
#: Other restricted unpicklers add them to read pickles that hold tensors.
TORCH_GLOBALS: dict[tuple[str, str], Callable[[], Any]] = {
    ("collections", "OrderedDict"): lambda: collections.OrderedDict,
    ("torch._utils", "_rebuild_tensor_v2"): lambda: _rebuild_tensor,
    ("torch._utils", "_rebuild_parameter"): lambda: _rebuild_parameter,
    # A tensor pickled on its own: the bytes are a nested ``torch.save`` of its storage.
    ("torch.storage", "_load_from_bytes"): lambda: load_torch_bytes,
}
for _name, _dtype in _STORAGE_DTYPES.items():
    TORCH_GLOBALS["torch", _name] = (lambda value: lambda: value)(np.dtype(_dtype))


class _Unpickler(pickle.Unpickler):
    """Unpickler of the allowlist; storages are looked up through ``open_storage``."""

    def __init__(self, file: Any, open_storage: Callable[[str, np.dtype, int], _Storage]) -> None:
        super().__init__(file, encoding="latin1")
        self._open_storage = open_storage

    def find_class(self, module: str, name: str) -> Any:
        factory = TORCH_GLOBALS.get((module, name))
        if factory is None:
            raise pickle.UnpicklingError(f"Refusing to load global '{module}.{name}'")
        return factory()

    def persistent_load(self, pid: Any) -> Any:
        if not isinstance(pid, tuple) or len(pid) < 5 or pid[0] != "storage":
            raise pickle.UnpicklingError(f"Unsupported persistent id {pid!r}")
        _, dtype, key, _location, size = pid[:5]
        if not isinstance(dtype, np.dtype):
            raise pickle.UnpicklingError(f"Unsupported storage type {dtype!r}")
        if len(pid) > 5 and pid[5] is not None:
            raise pickle.UnpicklingError("Views of storages are not supported")
        return self._open_storage(str(key), dtype, int(size))


def _no_storage(key: str, dtype: np.dtype, size: int) -> _Storage:
    raise pickle.UnpicklingError("Unexpected storage")


def _stored_offset(path: Path, info: zipfile.ZipInfo) -> int | None:
    """Where the bytes of an archive member start in the file, if it is not compressed."""
    if info.compress_type != zipfile.ZIP_STORED:
        return None
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        header = f.read(30)
    if len(header) != 30 or header[:4] != b"PK\x03\x04":
        return None
    name, extra = struct.unpack("<HH", header[26:30])
    return info.header_offset + 30 + name + extra


def _load_zip(data: bytes | Path, mmap_min: int | None = None) -> Any:
    """``data``: the bytes of the archive, or its path. With ``mmap_min`` (and a path),
    storages of at least that many bytes are memory-mapped instead of read."""
    path = data if isinstance(data, Path) else None
    with zipfile.ZipFile(path if path is not None else io.BytesIO(data)) as archive:
        names = archive.namelist()
        pickles = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(pickles) != 1:
            raise pickle.UnpicklingError("Not a torch.save archive (no data.pkl)")
        root = pickles[0][: -len("data.pkl")]
        if root + "byteorder" in names and archive.read(root + "byteorder").strip() != b"little":
            raise pickle.UnpicklingError("Only little-endian files are supported")
        storages: dict[str, _Storage] = {}

        def open_storage(key: str, dtype: np.dtype, size: int) -> _Storage:
            if key not in storages:
                storage = _Storage(dtype, size)
                info = archive.getinfo(f"{root}data/{key}")
                if info.file_size < size * dtype.itemsize:
                    raise pickle.UnpicklingError(f"Storage {key} is shorter than declared")
                start = None
                if path is not None and mmap_min is not None and info.file_size >= mmap_min:
                    start = _stored_offset(path, info)
                if start is not None:
                    storage.data = np.memmap(
                        path, dtype=dtype, mode="r", offset=start, shape=(size,)
                    )
                else:
                    storage.data = np.frombuffer(archive.read(info), dtype=dtype, count=size)
                storages[key] = storage
            return storages[key]

        return _Unpickler(io.BytesIO(archive.read(pickles[0])), open_storage).load()


def _load_legacy(data: bytes) -> Any:
    file = io.BytesIO(data)
    header = [_Unpickler(file, _no_storage).load() for _ in range(3)]
    if header[0] != _LEGACY_MAGIC:
        raise pickle.UnpicklingError("Not a file written by torch.save")
    if isinstance(header[2], dict) and not header[2].get("little_endian", True):
        raise pickle.UnpicklingError("Only little-endian files are supported")
    storages: dict[str, _Storage] = {}

    def open_storage(key: str, dtype: np.dtype, size: int) -> _Storage:
        return storages.setdefault(key, _Storage(dtype, size))

    result = _Unpickler(file, open_storage).load()
    keys = _Unpickler(file, _no_storage).load()
    pos = file.tell()
    # The storages follow in the order of ``keys``: a 64-bit element count, then the data.
    for key in keys:
        storage = storages.get(str(key))
        if storage is None or pos + 8 > len(data):
            raise pickle.UnpicklingError("Unexpected storage")
        size = int(np.frombuffer(data, dtype="<i8", count=1, offset=pos)[0])
        pos += 8
        if size != storage.size or pos + size * storage.dtype.itemsize > len(data):
            raise pickle.UnpicklingError(f"Storage {key} does not match its declaration")
        storage.data = np.frombuffer(data, dtype=storage.dtype, count=size, offset=pos)
        pos += size * storage.dtype.itemsize
    return result


def _resolve(obj: Any) -> Any:
    """``obj`` with the pending tensors (and bare storages) replaced by arrays."""
    if isinstance(obj, _Tensor):
        return obj.array()
    if isinstance(obj, _Storage):
        return np.array(obj.data)
    if isinstance(obj, dict):
        for key in obj:
            obj[key] = _resolve(obj[key])
        return obj
    if isinstance(obj, list):
        obj[:] = [_resolve(v) for v in obj]
        return obj
    if isinstance(obj, tuple):
        return tuple(_resolve(v) for v in obj)
    return obj


def load_torch_bytes(data: bytes) -> Any:
    """The object in the bytes of a ``torch.save`` file. Tensors whose storage has been
    read are arrays; a storage saved on its own stays a storage (see :func:`load_torch`)."""
    data = bytes(data)
    result = _load_zip(data) if data[:2] == b"PK" else _load_legacy(data)
    return result if isinstance(result, _Storage) else _resolve(result)


def load_torch(path: str | Path, *, mmap_min: int | None = None) -> Any:
    """Load a file written by ``torch.save``: tensors (and storages) as NumPy arrays.

    ``mmap_min``: tensors of at least that many bytes are returned as read-only
    ``np.memmap`` arrays (their bytes are read from the file when they are used). Only
    for the zip format, which stores them uncompressed.
    """
    path = Path(path)
    with open(path, "rb") as f:
        magic = f.read(2)
    if magic == b"PK":
        return _resolve(_load_zip(path, mmap_min))
    return _resolve(load_torch_bytes(path.read_bytes()))
