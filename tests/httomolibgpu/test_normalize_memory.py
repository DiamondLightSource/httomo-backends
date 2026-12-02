"""Registered normalization memory estimates against GPU allocations."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.normalize import dark_flat_field_correction, minus_log
from .memory import MaxMemoryHook

PROMOTIONS = [
    (np.bool_, np.float16),
    (np.int8, np.float16),
    (np.uint8, np.float16),
    (np.int16, np.float32),
    (np.uint16, np.float32),
    (np.int32, np.float64),
    (np.uint32, np.float64),
    (np.int64, np.float64),
    (np.uint64, np.float64),
    (np.float16, np.float16),
    (np.float32, np.float32),
    (np.float64, np.float64),
    (np.complex64, np.complex64),
    (np.complex128, np.complex128),
]


@pytest.mark.cupy
@pytest.mark.parametrize("dtype,out_dtype", PROMOTIONS)
@pytest.mark.parametrize("shape", [(17, 64, 128), (3, 5, 7)])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
def test_minus_log_promotions_and_rounding(
    dtype, out_dtype, shape, layout, ensure_clean_memory
):
    host = np.full(shape, 2, dtype=dtype)
    warm = minus_log(cp.asarray(host))
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(host, order="F" if layout == "F" else "C")
        if layout == "reversed":
            argument = argument[..., ::-1]
        output = minus_log(argument)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.prep.normalize", "minus_log")
    per, fixed = q.calculate_memory_bytes(shape[1:], np.dtype(dtype))
    assert shape[0] * per + fixed >= hook.max_mem
    assert output.dtype == np.dtype(out_dtype)
    assert output.shape == shape
    assert not cp.shares_memory(argument, output)


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("shape", [(17, 64, 128), (3, 5, 7)])
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
@pytest.mark.parametrize("calibration", ["image", "stack", "strided_stack", "mixed"])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_correction_means_diagnostics_and_rounding(
    dtype, shape, layout, calibration, diagnostics, ensure_clean_memory
):
    frameshape = shape[1:] if calibration == "image" else (32, *shape[1:])
    flat_dtype = np.float32 if calibration == "mixed" else dtype
    dark_dtype = np.uint16 if calibration == "mixed" else dtype
    flats = cp.full(
        frameshape, 2000, dtype=flat_dtype, order="F" if layout == "F" else "C"
    )
    darks = cp.full(
        frameshape, 100, dtype=dark_dtype, order="F" if layout == "F" else "C"
    )
    if calibration == "strided_stack":
        flats = flats[::2, ..., ::-1]
        darks = darks[::2, ..., ::-1]
    host = np.full(shape, 1000, dtype=dtype)
    options = dict(
        clipping_warning=diagnostics,
        flats_multiplier=1.2,
        darks_multiplier=0.5,
        upper_bound=2,
        lower_bound=0,
    )
    warm = dark_flat_field_correction(cp.asarray(host), flats, darks, **options)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(host, order="F" if layout == "F" else "C")
        if layout == "reversed":
            argument = argument[..., ::-1]
        output = dark_flat_field_correction(argument, flats, darks, **options)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery(
        "httomolibgpu.prep.normalize", "dark_flat_field_correction"
    )
    per, fixed = q.calculate_memory_bytes(shape[1:], np.dtype(dtype), **options)
    # Calibration storage was already resident before the measured call.
    assert shape[0] * per + fixed >= hook.max_mem
    assert output.dtype == cp.float32
    assert output.shape == shape


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("shape", [(1, 257, 513), (64, 257, 513)])
def test_large_clipping_reductions_and_shared_calibration_plane(
    dtype, shape, ensure_clean_memory
):
    flats = cp.full(shape[1:], 2000, dtype=cp.float32, order="F")
    darks = cp.full(shape[1:], 100, dtype=cp.uint16, order="F")
    host = np.full(shape, 1000, dtype=dtype)
    options = dict(clipping_warning=True, upper_bound=2, lower_bound=0)
    warm = dark_flat_field_correction(cp.asarray(host), flats, darks, **options)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.asarray(host)
        output = dark_flat_field_correction(argument, flats, darks, **options)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery(
        "httomolibgpu.prep.normalize", "dark_flat_field_correction"
    )
    per, fixed = q.calculate_memory_bytes(shape[1:], np.dtype(dtype), **options)
    assert shape[0] * per + fixed >= hook.max_mem
    assert output.shape == shape
