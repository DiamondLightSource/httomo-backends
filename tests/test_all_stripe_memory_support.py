"""Stage composition and shared sorting-workspace contracts for all-stripe removal."""

import numpy as np
import pytest

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.prep import (
    stripe,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery


def query():
    return MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_all_stripe")


def test_input_is_one_inplace_slab_and_scratch_is_shared(mocker):
    mocker.patch.object(stripe, "_sorting_workspace", return_value=100000)
    mocker.patch.object(stripe, "_sorting_median_local_workspace", return_value=0)
    per, fixed = query().calculate_memory_bytes((64, 65), np.dtype(np.float32))
    assert per == 64 * 65 * 4
    assert fixed > 100000
    assert (17 * per + fixed) - (per + fixed) == 16 * per


def test_both_sorting_stages_reuse_helper_with_native_parameters(mocker):
    workspace = mocker.patch.object(stripe, "_sorting_workspace", return_value=100000)
    mocker.patch.object(stripe, "_sorting_median_local_workspace", return_value=0)
    query().calculate_memory_bytes(
        (64, 65), np.dtype(np.float32), la_size=31, sm_size=7, dim=2
    )
    assert [call.kwargs for call in workspace.call_args_list] == [
        dict(size=31, dim=1),
        dict(size=7, dim=2),
    ]


def test_defaults_match_large_and_small_filter_stages(mocker):
    workspace = mocker.patch.object(stripe, "_sorting_workspace", return_value=100000)
    mocker.patch.object(stripe, "_sorting_median_local_workspace", return_value=0)
    query().calculate_memory_bytes((64, 65), np.dtype(np.float32))
    assert [call.kwargs for call in workspace.call_args_list] == [
        dict(size=61, dim=1),
        dict(size=21, dim=1),
    ]


def test_normalization_reserves_retired_indices_and_data(mocker):
    mocker.patch.object(stripe, "_sorting_workspace", return_value=1000000)
    mocker.patch.object(stripe, "_sorting_median_local_workspace", return_value=0)
    plain = query().calculate_memory_bytes((64, 65), np.dtype(np.float32))
    normalized = query().calculate_memory_bytes(
        (64, 65), np.dtype(np.float32), normalize=True
    )
    assert plain[0] == normalized[0]
    assert normalized[1] > plain[1]


def test_uniform_filter_allowance_survives_singleton_median_windows(mocker):
    mocker.patch.object(stripe, "_sorting_workspace", return_value=0)
    local = mocker.patch.object(
        stripe,
        "_sorting_median_local_workspace",
        side_effect=lambda dtype, size, dim: 1000000 if size == 10 else 0,
    )
    per, fixed = query().calculate_memory_bytes(
        (64, 65), np.dtype(np.float32), la_size=1, sm_size=1
    )
    assert fixed > 1000000
    assert any(call.args[1] == 10 for call in local.call_args_list)


@pytest.mark.parametrize("dtype", [np.uint16, np.float16, np.float64])
def test_only_native_float32_input_is_accepted(mocker, dtype):
    helper = mocker.patch.object(stripe, "_sorting_workspace")
    with pytest.raises(ValueError, match="float32"):
        query().calculate_memory_bytes((64, 65), np.dtype(dtype))
    helper.assert_not_called()


@pytest.mark.parametrize(
    "options",
    [
        {"la_size": 0},
        {"la_size": None},
        {"sm_size": 0},
        {"sm_size": 2.5},
        {"dim": 3},
        {"dim": True},
    ],
)
def test_invalid_filter_options_rejected_without_device_work(mocker, options):
    device = mocker.patch.object(
        stripe, "_sorting_median_local_workspace", return_value=0
    )
    with pytest.raises(ValueError):
        query().calculate_memory_bytes((64, 65), np.dtype(np.float32), **options)
