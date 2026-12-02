"""Memory and sizing checks for httomolibgpu.prep.normalize."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.normalize import (
    dark_flat_field_correction,
    minus_log,
)
from .memory import MaxMemoryHook


@pytest.mark.parametrize("dtype", ["uint16", "float32"])
@pytest.mark.parametrize("slices", [50, 121])
@pytest.mark.cupy
def test_dark_flat_field_correction_memoryhook(
    flats, darks, ensure_clean_memory, dtype, slices
):
    hook = MaxMemoryHook()
    data = cp.random.random_sample(
        (slices, flats.shape[1], flats.shape[2]), dtype=np.float32
    )
    if dtype == "uint16":
        darks = (darks * 1233).astype(np.uint16)
        flats = flats.astype(np.uint16)
        data = data.astype(np.uint16)
    with hook:
        dark_flat_field_correction(cp.copy(data), flats, darks).get()

    query = MethodsDatabaseQuery(
        "httomolibgpu.prep.normalize", "dark_flat_field_correction"
    )
    per_slice, fixed = query.calculate_memory_bytes(data.shape[1:], data.dtype)
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.parametrize("slices", [3, 10, 20])
@pytest.mark.cupy
def test_minus_log_memoryhook(ensure_clean_memory, slices):
    hook = MaxMemoryHook()
    data = cp.random.random_sample((slices, 2560, 2560), dtype=np.float32)

    with hook:
        minus_log(cp.copy(data))

    query = MethodsDatabaseQuery("httomolibgpu.prep.normalize", "minus_log")
    per_slice, fixed = query.calculate_memory_bytes(data.shape[1:], data.dtype)
    assert slices * per_slice + fixed >= hook.max_mem
