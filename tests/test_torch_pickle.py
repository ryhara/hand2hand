"""Reading files written by ``torch.save`` without torch (torch is needed to write them)."""

from __future__ import annotations

import io
import pickle

import numpy as np
import pytest

from hand2hand.io.legacy_pickle import load_legacy_pickle
from hand2hand.io.torch_pickle import load_torch, load_torch_bytes

torch = pytest.importorskip("torch")


def sample() -> dict:
    g = torch.Generator().manual_seed(0)
    base = torch.randn(6, 5, generator=g)
    return {
        "float": base,
        "transposed": base.T,  # shares the storage of "float"
        "slice": base[1:4, ::2],
        "double": torch.randn(3, generator=g, dtype=torch.float64),
        "long": torch.arange(12).reshape(3, 4),
        "bool": torch.tensor([True, False, True]),
        "scalar": torch.tensor(2.5),
        "empty": torch.zeros(0, 3),
        "nested": {"list": [torch.ones(2, dtype=torch.int32), 3, "text"], "none": None},
    }


def check(loaded, expected) -> None:
    if isinstance(expected, torch.Tensor):
        assert isinstance(loaded, np.ndarray) and loaded.dtype == expected.numpy().dtype
        np.testing.assert_array_equal(loaded, expected.numpy())
    elif isinstance(expected, dict):
        assert set(loaded) == set(expected)
        for key in expected:
            check(loaded[key], expected[key])
    elif isinstance(expected, list):
        assert len(loaded) == len(expected)
        for a, b in zip(loaded, expected):
            check(a, b)
    else:
        assert loaded == expected


@pytest.mark.parametrize("zipped", [True, False])
def test_reads_both_layouts(tmp_path, zipped):
    path = tmp_path / "data.pth"
    torch.save(sample(), path, _use_new_zipfile_serialization=zipped)
    check(load_torch(path), sample())


def test_maps_large_tensors_from_the_file(tmp_path):
    path = tmp_path / "data.pth"
    torch.save(sample(), path)
    loaded = load_torch(path, mmap_min=6 * 5 * 4)  # the float tensor and its views
    check(loaded, sample())
    assert isinstance(loaded["float"], np.memmap) and not loaded["float"].flags.writeable
    assert not isinstance(loaded["transposed"], np.memmap)  # not contiguous: a copy
    assert not isinstance(loaded["double"], np.memmap)
    # The old layout has no separate entries: everything is read.
    torch.save(sample(), path, _use_new_zipfile_serialization=False)
    check(load_torch(path, mmap_min=1), sample())


def test_reads_a_state_dict(tmp_path):
    module = torch.nn.Linear(3, 2)
    path = tmp_path / "ckpt.pth"
    torch.save({"network": module.state_dict(), "epoch": 3}, path)
    loaded = load_torch(path)
    assert loaded["epoch"] == 3
    np.testing.assert_array_equal(loaded["network"]["weight"], module.weight.detach().numpy())


def test_tensors_pickled_on_their_own(tmp_path):
    """``pickle.dump`` of tensors nests a ``torch.save`` of each storage in the pickle."""
    path = tmp_path / "data.pkl"
    data = {k: v for k, v in sample().items() if k != "nested"}
    with open(path, "wb") as f:
        pickle.dump({**data, "array": np.arange(4.0)}, f, protocol=4)
    loaded = load_legacy_pickle(path)
    np.testing.assert_array_equal(loaded.pop("array"), np.arange(4.0))
    check(loaded, data)


def test_refuses_other_globals():
    buffer = io.BytesIO()
    torch.save({"x": pickle.Pickler}, buffer)
    with pytest.raises(pickle.UnpicklingError, match="Refusing"):
        load_torch_bytes(buffer.getvalue())


def test_refuses_a_tensor_past_its_storage():
    buffer = io.BytesIO()
    torch.save(torch.zeros(4), buffer, _use_new_zipfile_serialization=False)
    data = buffer.getvalue()
    # Cut the storage short: the declared size no longer fits.
    with pytest.raises(pickle.UnpicklingError):
        load_torch_bytes(data[:-8])
    with pytest.raises(pickle.UnpicklingError, match="torch.save"):
        load_torch_bytes(pickle.dumps(1) * 4)
