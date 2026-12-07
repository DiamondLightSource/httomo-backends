"""Dtype promotion, shared means and optional normalization diagnostics."""

import numpy as np
import pytest

from httomo_backends.methods_database.query import MethodsDatabaseQuery


def query(method):
    return MethodsDatabaseQuery("httomolibgpu.prep.normalize", method)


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


@pytest.mark.parametrize("dtype,out_dtype", PROMOTIONS)
def test_minus_log_reserves_input_and_two_promoted_outputs(dtype, out_dtype):
    q = query("minus_log")
    assert q.get_memory_gpu_params().method == "module"
    per, fixed = q.calculate_memory_bytes((5, 7), np.dtype(dtype))
    assert per == 35 * (np.dtype(dtype).itemsize + 2 * np.dtype(out_dtype).itemsize)
    assert fixed >= 3 * 511


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_correction_reserves_float32_output_and_shared_means(dtype):
    q = query("dark_flat_field_correction")
    per, fixed = q.calculate_memory_bytes((5, 7), np.dtype(dtype))
    assert per == 35 * (np.dtype(dtype).itemsize + 4)
    assert fixed >= 3 * 35 * 4 + 4 * 511
    assert (17 * per + fixed) - (per + fixed) == 16 * per


def test_clipping_diagnostics_reserve_a_slab_mask_and_reduction_workspace():
    q = query("dark_flat_field_correction")
    default, fixed = q.calculate_memory_bytes((64, 128), np.dtype(np.float32))
    diagnostics, diag_fixed = q.calculate_memory_bytes(
        (64, 128), np.dtype(np.float32), clipping_warning=True
    )
    assert diagnostics - default >= 64 * 128
    assert diag_fixed > fixed


def test_bounds_and_multipliers_without_diagnostics_use_fused_kernel():
    q = query("dark_flat_field_correction")
    base = q.calculate_memory_bytes((64, 128), np.dtype(np.float32))
    assert base == q.calculate_memory_bytes(
        (64, 128),
        np.dtype(np.float32),
        flats_multiplier=2,
        darks_multiplier=0.5,
        upper_bound=2,
        lower_bound=0,
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int32])
def test_correction_rejects_unsupported_storage(dtype):
    with pytest.raises(ValueError, match="float32 or uint16"):
        query("dark_flat_field_correction").calculate_memory_bytes(
            (5, 7), np.dtype(dtype)
        )


@pytest.mark.parametrize(
    "dtype", [np.dtype("O"), np.dtype("U4"), np.dtype("datetime64[ns]")]
)
def test_minus_log_rejects_non_numeric_dtypes(dtype):
    with pytest.raises(ValueError, match="numeric CuPy dtype"):
        query("minus_log").calculate_memory_bytes((5, 7), dtype)
