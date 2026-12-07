"""Array-storage and local-workspace contracts without requiring a CUDA device."""

import numpy as np
import pytest

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.misc import (
    corr,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery


@pytest.mark.parametrize("method", ["median_filter", "remove_outlier"])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_registered_estimate_reserves_three_arrays_and_fixed_workspace(
    mocker, method, dtype
):
    workspace = mocker.patch.object(
        corr, "_median_kernel_workspace", return_value=123456
    )
    query = MethodsDatabaseQuery("httomolibgpu.misc.corr", method)
    assert query.get_memory_gpu_params().method == "module"
    assert query.get_memory_gpu_params().multiplier in (None, "None")
    per_slice, fixed = query.calculate_memory_bytes(
        (37, 65), np.dtype(dtype), kernel_size=7
    )
    assert per_slice == 3 * 37 * 65 * np.dtype(dtype).itemsize
    assert fixed >= 123456 + 3 * 511
    workspace.assert_called_once_with(np.dtype(dtype), 7)


def test_default_kernel_and_threshold_share_same_allocation_model(mocker):
    query = mocker.patch.object(corr, "_median_kernel_workspace", return_value=0)
    median = corr._calc_memory_bytes_median_filter(
        (17, 31), np.dtype(np.float32), dif=0
    )
    outlier = corr._calc_memory_bytes_remove_outlier(
        (17, 31), np.dtype(np.float32), dif=1000
    )
    assert median == outlier
    assert all(call.args[1] == 3 for call in query.call_args_list)


@pytest.mark.parametrize("kernel", [0, 2, 15, True, 3.5])
def test_invalid_kernel_rejected_before_cuda_queries(mocker, kernel):
    query = mocker.patch.object(corr, "_median_kernel_workspace")
    with pytest.raises(ValueError, match="kernel_size"):
        corr._calc_memory_bytes_median_filter(
            (17, 31), np.dtype(np.float32), kernel_size=kernel
        )
    query.assert_not_called()


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int32])
def test_unsupported_storage_rejected_before_cuda_queries(mocker, dtype):
    query = mocker.patch.object(corr, "_median_kernel_workspace")
    with pytest.raises(ValueError, match="float32 or uint16"):
        corr._calc_memory_bytes_median_filter((17, 31), np.dtype(dtype))
    query.assert_not_called()


def test_register_only_kernel_requires_no_local_memory_allowance():
    assert corr._median_local_memory_reserve(0, 24, 1536) == 0


def test_local_allowance_covers_device_thread_capacity_and_rounding():
    small = corr._median_local_memory_reserve(1376, 24, 1536)
    large = corr._median_local_memory_reserve(8792, 24, 1536)
    assert small >= 1376 * 24 * 1536
    assert large >= 8792 * 24 * 1536
    assert large > small
    assert large % (2 * 1024 * 1024) == 0
    assert corr._median_local_memory_reserve(1376, 48, 1536) > small


def test_kernel_query_uses_current_device_not_device_zero(mocker):
    from types import SimpleNamespace

    mocker.patch.object(corr.cupywrapper, "require_gpu")
    mocker.patch.object(
        corr.cupywrapper,
        "cp",
        SimpleNamespace(
            cuda=SimpleNamespace(runtime=SimpleNamespace(getDevice=lambda: 7))
        ),
    )
    workspace = mocker.patch.object(corr, "_median_device_workspace", return_value=42)
    assert corr._median_kernel_workspace(np.dtype(np.float32), 13) == 42
    workspace.assert_called_once_with(7, "float32", 13)
