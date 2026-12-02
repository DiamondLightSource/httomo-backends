"""Memory and sizing checks for httomolibgpu.prep.phase."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.prep.phase import (
    _calc_memory_bytes_for_slices_paganin_filter,
)
from httomolibgpu.prep.phase import paganin_filter
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [64, 128])
@pytest.mark.parametrize("dim_x", [81, 260, 320])
@pytest.mark.parametrize("dim_y", [340, 135, 96])
def test_paganin_filter_memoryhook(slices, dim_x, dim_y, ensure_clean_memory):
    data = cp.random.random_sample((slices, dim_x, dim_y), dtype=np.float32)
    hook = MaxMemoryHook()
    with hook:
        data_filtered = paganin_filter(cp.copy(data)).get()

    # make sure estimator function is within range (80% min, 100% max)
    max_mem = (
        hook.max_mem
    )  # the amount of memory in bytes needed for the method according to memoryhook

    # now we estimate how much of the total memory required for this data
    estimated_memory_bytes = _calc_memory_bytes_for_slices_paganin_filter(
        (slices, dim_x, dim_y), dtype=np.float32()
    )
    estimated_memory_mb = round(estimated_memory_bytes / (1024**2), 2)
    max_mem_mb = round(max_mem / (1024**2), 2)

    # now we compare both memory estimations
    difference_mb = abs(estimated_memory_mb - max_mem_mb)
    percents_relative_maxmem = round((difference_mb / max_mem_mb) * 100)
    # the estimated_memory_mb should be LARGER or EQUAL to max_mem_mb
    # the resulting percent value should not deviate from max_mem on more than 20%
    assert estimated_memory_mb >= max_mem_mb
    assert percents_relative_maxmem <= 1


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(1, 3, 5), (1, 17, 29), (1, 512, 512), (3, 65, 127)])
@pytest.mark.parametrize("layout", ["C", "F"])
@pytest.mark.parametrize(
    "padding,pad",
    [
        ("next_power_of_2", None),
        ("next_fast_length", None),
        ("use_pad_x_y", [0, 0]),
        ("use_pad_x_y", [7, 3]),
    ],
)
def test_paganin_dtype_padding_and_small_stack_memory(
    dtype, shape, layout, padding, pad, ensure_clean_memory
):
    from httomo_backends.methods_database.query import MethodsDatabaseQuery

    options = dict(calculate_padding_value_method=padding, pad_x_y=pad)
    data = cp.ones(shape, dtype=dtype)
    hook = MaxMemoryHook()
    with hook:
        result = paganin_filter(cp.array(data, order=layout), **options)
        cp.cuda.Device().synchronize()
    query = MethodsDatabaseQuery("httomolibgpu.prep.phase", "paganin_filter")
    estimate = query.calculate_memory_bytes_for_slices(
        shape, np.dtype(dtype), **options
    )
    assert estimate >= hook.max_mem
    assert result.shape == shape
    assert result.dtype == cp.float32
    assert not cp.shares_memory(result, data)


def test_paganin_estimation_uses_dtype_and_no_image_probe(monkeypatch):
    from unittest.mock import MagicMock

    plan = MagicMock()
    plan.work_area.mem.size = 0
    factory = MagicMock(return_value=plan)
    monkeypatch.setattr(cp.cuda.cufft, "PlanNd", factory)

    def unexpected_image(*args, **kwargs):
        raise AssertionError("shape-only estimation must not allocate an image stack")

    monkeypatch.setattr(cp, "empty", unexpected_image)
    estimate = _calc_memory_bytes_for_slices_paganin_filter(
        (1, 512, 512), np.uint16, calculate_padding_value_method="next_fast_length"
    )
    float_estimate = _calc_memory_bytes_for_slices_paganin_filter(
        (1, 512, 512), np.float32, calculate_padding_value_method="next_fast_length"
    )
    assert float_estimate - estimate == 512 * 512 * 2
    assert factory.call_args.args == (
        (512, 512),
        (512, 512),
        1,
        512 * 512,
        (512, 512),
        1,
        512 * 512,
        cp.cuda.cufft.CUFFT_C2C,
        1,
        "C",
        2,
        None,
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int16])
def test_paganin_estimation_rejects_unsupported_dtype(dtype):
    with pytest.raises(ValueError, match="uint16 or float32"):
        _calc_memory_bytes_for_slices_paganin_filter((1, 17, 29), dtype)
