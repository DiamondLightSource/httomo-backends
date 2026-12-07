"""GPU regression checks for signed stitching memory and output dimensions."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.misc.morph import sino_360_to_180
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize(
    "overlap", [0, 0.5, 1, 3, 3.5, 4.5, 31, 60, -1, -3, -3.5, -31, -60, -63]
)
@pytest.mark.parametrize("layout", ["C", "F", "reversed"])
def test_memory_and_output_shape(dtype, side, overlap, layout, ensure_clean_memory):
    host = np.ones((65, 3, 64), dtype=dtype)
    kwargs = dict(overlap=overlap, side=side)
    warm = sino_360_to_180(cp.asarray(host), **kwargs)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(host, order="F" if layout == "F" else "C")
        if layout == "reversed":
            argument = argument[..., ::-1]
        result = sino_360_to_180(argument, **kwargs)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.misc.morph", "sino_360_to_180")
    per_slice, fixed = q.calculate_memory_bytes((65, 64), np.dtype(dtype), **kwargs)
    out_views, out_width = q.calculate_output_dims((65, 64), **kwargs)
    assert result.shape == (out_views, 3, out_width)
    assert result.dtype == dtype
    assert result.flags.c_contiguous
    assert 3 * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("shape", [(2, 1, 8), (3, 1, 8), (4, 2, 16), (64, 1, 64)])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("overlap", [0, 1, -3])
def test_tiny_and_even_projection_counts(shape, dtype, overlap, ensure_clean_memory):
    host = np.ones(shape, dtype=dtype)
    # Warm kernels so compilation/context initialization does not affect hooks.
    warm = sino_360_to_180(cp.asarray(host), overlap=overlap)
    del warm
    hook = MaxMemoryHook()
    with hook:
        argument = cp.asarray(host)
        result = sino_360_to_180(argument, overlap=overlap)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.misc.morph", "sino_360_to_180")
    per_slice, fixed = q.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), overlap=overlap
    )
    dims = q.calculate_output_dims((shape[0], shape[2]), overlap=overlap)
    assert result.shape == (dims[0], shape[1], dims[1])
    assert shape[1] * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("overlap", [2, 1000, -1000])
def test_large_blending_and_edge_padding(dtype, side, overlap, ensure_clean_memory):
    # A large boundary plane exceeds the fixed rounding allowance, exposing
    # omitted edge-copy storage that tiny arrays would fail to detect.
    shape = (1801, 3, 1080)
    host = np.ones(shape, dtype=dtype)
    kwargs = dict(overlap=overlap, side=side)
    warm = sino_360_to_180(cp.asarray(host), **kwargs)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.asarray(host)
        result = sino_360_to_180(argument, **kwargs)
        cp.cuda.Device().synchronize()
    q = MethodsDatabaseQuery("httomolibgpu.misc.morph", "sino_360_to_180")
    per_slice, fixed = q.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), **kwargs
    )
    dims = q.calculate_output_dims((shape[0], shape[2]), **kwargs)
    assert result.shape == (dims[0], shape[1], dims[1])
    assert shape[1] * per_slice + fixed >= hook.max_mem
