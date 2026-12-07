"""Memory and sizing checks for httomolibgpu.misc.denoise."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.misc.denoise import (
    nonlinear_diffusion,
    total_generalised_variation,
    total_variation_FGP,
    total_variation_PD,
    total_variation_ROF,
    total_variation_SB,
)
from .memory import MaxMemoryHook


@pytest.mark.parametrize(
    "shape", [(8, 128, 128), (1, 128, 128), (3, 37, 65), (1, 1, 1)]
)
@pytest.mark.parametrize("half_precision", [False, True])
@pytest.mark.parametrize("non_c_contiguous", [False, True])
@pytest.mark.cupy
def test_denoiser_ROF_TV_memoryhook(
    ensure_clean_memory, shape, half_precision, non_c_contiguous
):
    # Warm the kernels before measuring the live array allocations.
    warm = cp.ones(shape, dtype=cp.float32)
    result = total_variation_ROF(
        warm, regularisation_parameter=1.0, iterations=2, half_precision=half_precision
    )
    cp.cuda.get_current_stream().synchronize()
    del warm, result

    hook = MaxMemoryHook()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        with hook:
            data = cp.ones(shape, dtype=cp.float32)
            if non_c_contiguous:
                data = data.swapaxes(1, 2)
            result = total_variation_ROF(
                data,
                regularisation_parameter=1.0,
                iterations=5,
                half_precision=half_precision,
            )
            cp.cuda.get_current_stream().synchronize()
            del data, result
        pool.free_all_blocks()

    query = MethodsDatabaseQuery("httomolibgpu.misc.denoise", "total_variation_ROF")
    per_slice, fixed = query.calculate_memory_bytes(
        shape[1:], np.dtype("float32"), half_precision=half_precision
    )
    estimate = shape[0] * per_slice + fixed
    assert estimate >= hook.max_mem
    if shape == (8, 128, 128):
        assert estimate <= 1.25 * hook.max_mem


@pytest.mark.parametrize(
    "shape", [(8, 128, 128), (1, 128, 128), (3, 37, 65), (1, 1, 1)]
)
@pytest.mark.parametrize("half_precision", [False, True])
@pytest.mark.parametrize("non_c_contiguous", [False, True])
@pytest.mark.cupy
def test_denoiser_PD_TV_memoryhook(
    ensure_clean_memory, shape, half_precision, non_c_contiguous
):
    # Warm the kernels before measuring the live array allocations.
    warm = cp.ones(shape, dtype=cp.float32)
    result = total_variation_PD(
        warm, regularisation_parameter=1.0, iterations=2, half_precision=half_precision
    )
    cp.cuda.get_current_stream().synchronize()
    del warm, result

    hook = MaxMemoryHook()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        with hook:
            data = cp.ones(shape, dtype=cp.float32)
            if non_c_contiguous:
                data = data.swapaxes(1, 2)
            result = total_variation_PD(
                data,
                regularisation_parameter=1.0,
                iterations=5,
                half_precision=half_precision,
            )
            cp.cuda.get_current_stream().synchronize()
            del data, result
        pool.free_all_blocks()

    query = MethodsDatabaseQuery("httomolibgpu.misc.denoise", "total_variation_PD")
    per_slice, fixed = query.calculate_memory_bytes(
        shape[1:], np.dtype("float32"), half_precision=half_precision
    )
    estimate = shape[0] * per_slice + fixed
    assert estimate >= hook.max_mem
    if shape == (8, 128, 128):
        assert estimate <= 1.2 * hook.max_mem


@pytest.mark.parametrize(
    "shape", [(8, 128, 128), (1, 128, 128), (3, 37, 65), (1, 1, 1)]
)
@pytest.mark.parametrize("half_precision", [False, True])
@pytest.mark.parametrize("non_c_contiguous", [False, True])
@pytest.mark.cupy
def test_denoiser_SB_TV_memoryhook(
    ensure_clean_memory, shape, half_precision, non_c_contiguous
):
    # Warm the kernels before measuring the live array allocations.
    warm = cp.ones(shape, dtype=cp.float32)
    result = total_variation_SB(
        warm, regularisation_parameter=1.0, iterations=2, half_precision=half_precision
    )
    cp.cuda.get_current_stream().synchronize()
    del warm, result

    hook = MaxMemoryHook()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        with hook:
            data = cp.ones(shape, dtype=cp.float32)
            if non_c_contiguous:
                data = data.swapaxes(1, 2)
            result = total_variation_SB(
                data,
                regularisation_parameter=1.0,
                iterations=5,
                half_precision=half_precision,
            )
            cp.cuda.get_current_stream().synchronize()
            del data, result
        pool.free_all_blocks()

    query = MethodsDatabaseQuery("httomolibgpu.misc.denoise", "total_variation_SB")
    per_slice, fixed = query.calculate_memory_bytes(
        shape[1:], np.dtype("float32"), half_precision=half_precision
    )
    estimate = shape[0] * per_slice + fixed
    assert estimate >= hook.max_mem
    if shape == (8, 128, 128):
        assert estimate <= 1.2 * hook.max_mem


@pytest.mark.parametrize(
    "shape", [(8, 128, 128), (1, 128, 128), (3, 37, 65), (1, 1, 1)]
)
@pytest.mark.parametrize("half_precision", [False, True])
@pytest.mark.parametrize("non_c_contiguous", [False, True])
@pytest.mark.cupy
def test_denoiser_FGP_TV_memoryhook(
    ensure_clean_memory, shape, half_precision, non_c_contiguous
):
    # Warm the kernels before measuring the live array allocations.
    warm = cp.ones(shape, dtype=cp.float32)
    result = total_variation_FGP(
        warm, regularisation_parameter=1.0, iterations=2, half_precision=half_precision
    )
    cp.cuda.get_current_stream().synchronize()
    del warm, result

    hook = MaxMemoryHook()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        with hook:
            data = cp.ones(shape, dtype=cp.float32)
            if non_c_contiguous:
                data = data.swapaxes(1, 2)
            result = total_variation_FGP(
                data,
                regularisation_parameter=1.0,
                iterations=5,
                half_precision=half_precision,
            )
            cp.cuda.get_current_stream().synchronize()
            del data, result
        pool.free_all_blocks()

    query = MethodsDatabaseQuery("httomolibgpu.misc.denoise", "total_variation_FGP")
    per_slice, fixed = query.calculate_memory_bytes(
        shape[1:], np.dtype("float32"), half_precision=half_precision
    )
    estimate = shape[0] * per_slice + fixed
    assert estimate >= hook.max_mem
    if shape == (8, 128, 128):
        assert estimate <= 1.2 * hook.max_mem


@pytest.mark.parametrize(
    "shape", [(8, 128, 128), (1, 128, 128), (3, 37, 65), (1, 1, 1)]
)
@pytest.mark.parametrize("half_precision", [False, True])
@pytest.mark.parametrize("non_c_contiguous", [False, True])
@pytest.mark.cupy
def test_denoiser_TGV_memoryhook(
    ensure_clean_memory, shape, half_precision, non_c_contiguous
):
    # Warm the kernels before measuring the live array allocations.
    warm = cp.ones(shape, dtype=cp.float32)
    result = total_generalised_variation(
        warm, regularisation_parameter=1.0, iterations=2, half_precision=half_precision
    )
    cp.cuda.get_current_stream().synchronize()
    del warm, result

    hook = MaxMemoryHook()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        with hook:
            data = cp.ones(shape, dtype=cp.float32)
            if non_c_contiguous:
                data = data.swapaxes(1, 2)
            result = total_generalised_variation(
                data,
                regularisation_parameter=1.0,
                iterations=5,
                half_precision=half_precision,
            )
            cp.cuda.get_current_stream().synchronize()
            del data, result
        pool.free_all_blocks()

    query = MethodsDatabaseQuery(
        "httomolibgpu.misc.denoise", "total_generalised_variation"
    )
    per_slice, fixed = query.calculate_memory_bytes(
        shape[1:], np.dtype("float32"), half_precision=half_precision
    )
    estimate = shape[0] * per_slice + fixed
    assert estimate >= hook.max_mem
    if shape == (8, 128, 128):
        assert estimate <= 1.2 * hook.max_mem


@pytest.mark.parametrize(
    "shape", [(8, 128, 128), (1, 128, 128), (3, 37, 65), (1, 1, 1)]
)
@pytest.mark.parametrize("penalty_type", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("non_c_contiguous", [False, True])
@pytest.mark.cupy
def test_denoiser_NDF_memoryhook(
    ensure_clean_memory, shape, penalty_type, non_c_contiguous
):
    # Warm the kernels before measuring the live array allocations.
    warm = cp.ones(shape, dtype=cp.float32)
    result = nonlinear_diffusion(
        warm, regularisation_parameter=1.0, iterations=2, penalty_type=penalty_type
    )
    cp.cuda.get_current_stream().synchronize()
    del warm, result

    hook = MaxMemoryHook()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        with hook:
            data = cp.ones(shape, dtype=cp.float32)
            if non_c_contiguous:
                data = data.swapaxes(1, 2)
            result = nonlinear_diffusion(
                data,
                regularisation_parameter=1.0,
                iterations=5,
                penalty_type=penalty_type,
            )
            cp.cuda.get_current_stream().synchronize()
            del data, result
        pool.free_all_blocks()

    query = MethodsDatabaseQuery("httomolibgpu.misc.denoise", "nonlinear_diffusion")
    per_slice, fixed = query.calculate_memory_bytes(
        shape[1:], np.dtype("float32"), penalty_type=penalty_type
    )
    estimate = shape[0] * per_slice + fixed
    assert estimate >= hook.max_mem
    if shape == (8, 128, 128):
        assert estimate <= 1.35 * hook.max_mem
