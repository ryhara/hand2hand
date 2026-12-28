"""Reading ``.npz`` archives, with memory mapping for large uncompressed members."""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np


def load_npz(path: str | Path, names: list[str] | None = None, *, mmap: tuple[str, ...] = ()):
    """Load arrays from an ``.npz`` file.

    Members listed in ``mmap`` are memory-mapped (read-only) instead of read into
    memory, if they are stored uncompressed; otherwise they are read normally.
    Object arrays are never loaded (``allow_pickle=False``).
    """
    out = {}
    with np.load(path, allow_pickle=False) as data:
        for name in names if names is not None else data.files:
            out[name] = None if name in mmap else data[name]
    for name in mmap:
        out[name] = _memmap_member(path, name)
    return out


def _memmap_member(path: str | Path, name: str) -> np.ndarray:
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(f"{name}.npy")
        if info.compress_type != zipfile.ZIP_STORED:
            with zf.open(info) as f:
                return np.lib.format.read_array(f, allow_pickle=False)
    with open(path, "rb") as f:
        # Local file header: 30 bytes + file name + extra field, then the data.
        f.seek(info.header_offset)
        header = f.read(30)
        name_len = int.from_bytes(header[26:28], "little")
        extra_len = int.from_bytes(header[28:30], "little")
        f.seek(info.header_offset + 30 + name_len + extra_len)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        offset = f.tell()
    return np.memmap(
        path, dtype=dtype, mode="r", shape=shape, offset=offset, order="F" if fortran else "C"
    )
