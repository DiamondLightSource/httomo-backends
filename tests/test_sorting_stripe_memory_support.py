"""Input-slab and shared sorting-scratch planning without GPU execution."""

import numpy as np
import pytest

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.prep import (
    stripe,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery


def query():
    return MethodsDatabaseQuery(
        "httomolibgpu.prep.stripe", "remove_stripe_based_sorting"
    )


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_one_input_slab_and_fixed_sinogram_scratch(mocker, dtype):
    mocker.patch.object(stripe, "_sorting_median_local_workspace", return_value=0)
    per, fixed = query().calculate_memory_bytes((129, 127), np.dtype(dtype))
    assert query().get_memory_gpu_params().method == "module"
    assert per == 129 * 127 * np.dtype(dtype).itemsize
    # Two int64 permutations and sorted/filtered/corrected data must fit in
    # scratch even for a single-row slab; scratch is not a fraction of the slab.
    assert fixed >= 129 * 127 * (2 * 8 + 3 * np.dtype(dtype).itemsize)
    assert (17 * per + fixed) - (per + fixed) == 16 * per


@pytest.mark.parametrize(
    "width,size", [(64, 5), (1999, 19), (2000, 20), (2001, 21), (4096, 21)]
)
def test_automatic_size_matches_library_policy(mocker, width, size):
    workspace = mocker.patch.object(stripe, "_sorting_workspace", return_value=1234)
    per, fixed = query().calculate_memory_bytes(
        (65, width), np.dtype(np.float32), size=None, dim=2
    )
    assert per == 65 * width * 4
    assert fixed == 1234
    assert workspace.call_args.kwargs == dict(size=size, dim=2)


def test_default_size_and_local_workspace_are_forwarded(mocker):
    workspace = mocker.patch.object(
        stripe, "_sorting_median_local_workspace", return_value=0
    )
    _, base = query().calculate_memory_bytes((65, 127), np.dtype(np.float32))
    workspace.assert_called_with(np.dtype(np.float32), 11, 1)
    workspace.return_value = 123456
    _, changed = query().calculate_memory_bytes((65, 127), np.dtype(np.float32))
    assert changed - base == 123456


@pytest.mark.parametrize(
    "options",
    [
        {"size": 0},
        {"size": -3},
        {"size": True},
        {"size": 3.5},
        {"dim": 0},
        {"dim": 3},
        {"dim": True},
    ],
)
def test_invalid_filter_options_rejected_before_device_query(mocker, options):
    device = mocker.patch.object(stripe, "_sorting_median_local_workspace")
    with pytest.raises(ValueError):
        query().calculate_memory_bytes((65, 127), np.dtype(np.float32), **options)
    device.assert_not_called()


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int32])
def test_unsupported_dtype_rejected_before_device_query(mocker, dtype):
    device = mocker.patch.object(stripe, "_sorting_median_local_workspace")
    with pytest.raises(ValueError, match="float32 or uint16"):
        query().calculate_memory_bytes((65, 127), np.dtype(dtype))
    device.assert_not_called()


def test_device_local_bound_uses_full_window_and_active_device(mocker):
    from contextlib import nullcontext
    from types import SimpleNamespace

    devices = []
    fake = SimpleNamespace(
        cuda=SimpleNamespace(
            Device=lambda device: (devices.append(device) or nullcontext()),
            runtime=SimpleNamespace(
                getDeviceProperties=lambda device: dict(
                    multiProcessorCount=24, maxThreadsPerMultiProcessor=1536
                )
            ),
        )
    )
    mocker.patch.object(stripe.cupywrapper, "cp", fake)
    reserve = mocker.patch.object(
        stripe, "_median_local_memory_reserve", return_value=42
    )
    stripe._sorting_device_median_workspace.cache_clear()
    try:
        assert stripe._sorting_device_median_workspace(3, "uint16", 21, 2) == 42
        reserve.assert_called_once_with(21 * 21 * 2, 24, 1536)
        assert devices == [3]
        assert stripe._sorting_device_median_workspace(3, "uint16", 1, 1) == 0
    finally:
        stripe._sorting_device_median_workspace.cache_clear()
