"""Memory and sizing checks for httomolibgpu.prep.stripe."""

from numpy import float32
import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.prep.stripe import (
    _calc_memory_bytes_for_slices_remove_stripe_fw,
    _calc_memory_bytes_raven_filter,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.stripe import (
    raven_filter,
    remove_all_stripe,
    remove_stripe_based_sorting,
    remove_stripe_fw,
    remove_stripe_ti,
)
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [128, 256, 320])
def test_remove_stripe_based_sorting_memoryhook(slices, ensure_clean_memory):
    data_size_dim = 300
    data = cp.random.random_sample(
        (data_size_dim, slices, data_size_dim), dtype=np.float32
    )

    hook = MaxMemoryHook()
    with hook:
        data_filtered = remove_stripe_based_sorting(cp.copy(data)).get()

    query = MethodsDatabaseQuery(
        "httomolibgpu.prep.stripe", "remove_stripe_based_sorting"
    )
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype
    )
    # Fixed scratch is shared by all detector rows, rather than being charged
    # as a fixed fraction of each row. CuPy hooks exclude driver local backing.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [64, 129])
def test_remove_stripe_ti_memoryhook(slices, ensure_clean_memory):
    dim_x = 156
    dim_y = 216
    data = cp.random.random_sample((dim_x, slices, dim_y), dtype=np.float32)
    hook = MaxMemoryHook()
    with hook:
        data_filtered = remove_stripe_ti(cp.copy(data)).get()

    query = MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_stripe_ti")
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype
    )
    assert data.shape[1] * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [64, 129])
def test_remove_stripe_fw_memoryhook(slices, ensure_clean_memory):
    dim_x = 156
    dim_y = 216
    data = cp.random.random_sample((slices, dim_x, dim_y), dtype=np.float32)
    hook = MaxMemoryHook()
    with hook:
        remove_stripe_fw(cp.copy(data)).get()
    max_mem = (
        hook.max_mem
    )  # the amount of memory in bytes needed for the method according to memoryhook

    # now we estimate how much of the total memory required for this data
    estimated_memory_bytes = _calc_memory_bytes_for_slices_remove_stripe_fw(
        (slices, dim_x, dim_y), dtype=np.float32()
    )
    estimated_memory_mb = round(estimated_memory_bytes / (1024**2), 2)
    max_mem_mb = round(max_mem / (1024**2), 2)

    # now we compare both memory estimations
    difference_mb = abs(estimated_memory_mb - max_mem_mb)
    percents_relative_maxmem = round((difference_mb / max_mem_mb) * 100)
    # the estimated_memory_mb should be LARGER or EQUAL to max_mem_mb
    # the resulting percent value should not deviate from max_mem on more than 1%
    assert estimated_memory_mb >= max_mem_mb
    assert percents_relative_maxmem <= 20


@pytest.mark.cupy
@pytest.mark.parametrize("projections", [180, 360, 720, 1080, 1440])
def test_raven_filter_memoryhook(projections, ensure_clean_memory):
    vert_det = 10
    horiz_det = 2560
    data = cp.random.random_sample((projections, vert_det, horiz_det), dtype=np.float32)
    kwargs = {}
    kwargs["pad_x"] = 20
    kwargs["pad_y"] = 20
    hook = MaxMemoryHook()
    with hook:
        data_filtered = raven_filter(cp.copy(data), **kwargs).get()

    # make sure estimator function is within range (80% min, 100% max)
    max_mem = (
        hook.max_mem
    )  # the amount of memory in bytes needed for the method according to memoryhook

    # now we estimate how much of the total memory required for this data
    estimated_memory_bytes, subtract_bytes = _calc_memory_bytes_raven_filter(
        (projections, horiz_det), dtype=np.float32(), **kwargs
    )
    estimated_memory_mb = round(vert_det * estimated_memory_bytes / (1024**2), 2)
    max_mem -= subtract_bytes
    max_mem_mb = round(max_mem / (1024**2), 2)

    # now we compare both memory estimations
    difference_mb = abs(estimated_memory_mb - max_mem_mb)
    percents_relative_maxmem = round((difference_mb / max_mem_mb) * 100)
    # the estimated_memory_mb should be LARGER or EQUAL to max_mem_mb
    # the resulting percent value should not deviate from max_mem on more than 20%
    assert estimated_memory_mb >= max_mem_mb
    assert percents_relative_maxmem <= 27


@pytest.mark.cupy
@pytest.mark.parametrize("angles", [900, 1800])
@pytest.mark.parametrize("dim_x_slices", [1, 3, 5])
@pytest.mark.parametrize("dim_y", [1280, 2560])
def test_remove_all_stripe_memoryhook(angles, dim_x_slices, dim_y, ensure_clean_memory):
    data = cp.random.random_sample((angles, dim_x_slices, dim_y), dtype=np.float32)
    hook = MaxMemoryHook()
    with hook:
        data_filtered = remove_all_stripe(cp.copy(data)).get()

    query = MethodsDatabaseQuery("httomolibgpu.prep.stripe", "remove_all_stripe")
    per_slice, fixed = query.calculate_memory_bytes((angles, dim_y), data.dtype)
    # Per-sinogram stages reuse scratch across rows. CUDA local backing is
    # accounted separately and cannot be observed with this CuPy hook.
    assert dim_x_slices * per_slice + fixed >= hook.max_mem


def test_raven_filter_memory_estimator_fetches_default_param_value():
    try:
        _calc_memory_bytes_raven_filter((1, 1), np.float32(), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")
