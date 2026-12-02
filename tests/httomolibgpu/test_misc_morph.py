"""Memory and sizing checks for httomolibgpu.misc.morph."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.misc.morph import (
    _calc_memory_bytes_data_resampler,
    _calc_memory_bytes_sino_360_to_180,
    _calc_output_dim_sino_360_to_180,
)
from httomolibgpu.misc.morph import (
    data_resampler,
    sino_360_to_180,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("interpolation", ["nearest", "linear"])
@pytest.mark.parametrize("slices", [1, 3, 10])
@pytest.mark.parametrize("newshape", [[256, 256], [500, 500], [1000, 1000]])
def test_data_sampler_memoryhook(slices, newshape, interpolation, ensure_clean_memory):
    recon_size = 2560
    data = cp.random.random_sample((recon_size, slices, recon_size), dtype=cp.float32)
    kwargs = {}
    kwargs["newshape"] = newshape
    kwargs["interpolation"] = interpolation
    kwargs["axis"] = 1

    hook = MaxMemoryHook()
    with hook:
        scaled_data = data_resampler(cp.copy(data), **kwargs)
    assert scaled_data.shape == (newshape[0], slices, newshape[1])

    per, fixed = _calc_memory_bytes_data_resampler(
        (recon_size, recon_size), data.dtype, **kwargs
    )
    assert slices * per + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("angles", [1800, 3600])
@pytest.mark.parametrize("slices", [3, 5])
@pytest.mark.parametrize("det_x", [1080, 2160])
def test_sino_360_to_180_memoryhook(
    ensure_clean_memory,
    det_x: int,
    slices: int,
    angles: int,
):
    overlap = 1
    shape = (angles, slices, det_x)
    data = cp.random.random_sample(shape, dtype=np.float32)

    # Run method to see actual memory usage
    hook = MaxMemoryHook()
    with hook:
        sino_360_to_180(cp.copy(data), overlap)

    query = MethodsDatabaseQuery("httomolibgpu.misc.morph", "sino_360_to_180")
    per_slice, fixed = query.calculate_memory_bytes(
        (shape[0], shape[2]), data.dtype, overlap=overlap
    )
    assert slices * per_slice + fixed >= hook.max_mem


def test_data_resampler_memory_estimator_fetches_default_param_value():
    try:
        _calc_memory_bytes_data_resampler((2, 2), np.float32(), **{"newshape": (1, 1)})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_sino_360_to_180_output_dims_calculator_fetches_default_param_value():
    try:
        _calc_output_dim_sino_360_to_180((4, 8), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_sino_360_to_180_memory_estimator_fetches_default_param_value():
    try:
        _calc_memory_bytes_sino_360_to_180((4, 8), np.float32(), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")
