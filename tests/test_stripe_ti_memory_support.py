"""TI padding, precision and cached FFT workspace planning contracts."""

import numpy as np
import pytest

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.prep import (
    stripe,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery


def query():
    return MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_stripe_ti")


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_odd_width_retains_original_and_padded_slab(mocker, dtype):
    mocker.patch.object(stripe, "cufft_estimate_1d", return_value=0)
    odd, fixed_odd = query().calculate_memory_bytes((64, 255), np.dtype(dtype))
    even, fixed_even = query().calculate_memory_bytes((64, 256), np.dtype(dtype))
    # Both use the same even FFT width. Odd input additionally retains its
    # original allocation, rather than replacing it with a sliced-size output.
    assert odd - even == 64 * 255 * np.dtype(dtype).itemsize
    assert fixed_odd == fixed_even


@pytest.mark.parametrize(
    "dtype,forward",
    [(np.float32, stripe.CufftType.CUFFT_R2C), (np.uint16, stripe.CufftType.CUFFT_D2Z)],
)
def test_fft_queries_use_even_width_and_correct_precision(mocker, dtype, forward):
    estimate = mocker.patch.object(stripe, "cufft_estimate_1d", return_value=0)
    query().calculate_memory_bytes((64, 65), np.dtype(dtype))
    calls = [call.kwargs for call in estimate.call_args_list]
    assert all(call["nx"] == 66 for call in calls)
    assert [(call["fft_type"], call["batch"]) for call in calls] == [
        (forward, 1),
        (forward, 200),
        (stripe.CufftType.CUFFT_Z2D, 1),
        (stripe.CufftType.CUFFT_Z2D, 200),
        (stripe.CufftType.CUFFT_D2Z, 1),
    ]


def test_cached_forward_inverse_and_gamma_workspaces_remain_reserved(mocker):
    estimate = mocker.patch.object(stripe, "cufft_estimate_1d", return_value=0)
    baseline, fixed = query().calculate_memory_bytes((64, 64), np.dtype(np.float32))

    def workspace(nx, fft_type, batch):
        if fft_type == stripe.CufftType.CUFFT_R2C and batch == 200:
            return 200 * 1024
        if fft_type == stripe.CufftType.CUFFT_Z2D and batch == 1:
            return 2048
        if fft_type == stripe.CufftType.CUFFT_D2Z:
            return 4096
        return 0

    estimate.side_effect = workspace
    updated, updated_fixed = query().calculate_memory_bytes(
        (64, 64), np.dtype(np.float32)
    )
    assert updated - baseline == 1024 + 2048
    assert updated_fixed - fixed == 4096


def test_uint16_does_not_halve_higher_precision_workspaces(mocker):
    mocker.patch.object(stripe, "cufft_estimate_1d", return_value=0)
    f32, fixed32 = query().calculate_memory_bytes((64, 64), np.dtype(np.float32))
    u16, fixed16 = query().calculate_memory_bytes((64, 64), np.dtype(np.uint16))
    assert u16 > f32 / 2
    assert fixed16 == fixed32


def test_beta_changes_filter_values_not_allocation_sizes(mocker):
    mocker.patch.object(stripe, "cufft_estimate_1d", return_value=0)
    assert query().calculate_memory_bytes(
        (64, 65), np.dtype(np.float32), beta=0.01
    ) == query().calculate_memory_bytes((64, 65), np.dtype(np.float32), beta=0.5)


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int32])
def test_unsupported_dtype_rejected_before_fft_query(mocker, dtype):
    estimate = mocker.patch.object(stripe, "cufft_estimate_1d")
    with pytest.raises(ValueError, match="float32 or uint16"):
        query().calculate_memory_bytes((64, 64), np.dtype(dtype))
    estimate.assert_not_called()
