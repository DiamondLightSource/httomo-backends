"""Memory and sizing checks for httomolibgpu.recon.algorithm."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.recon.algorithm import (
    _calc_memory_bytes_FBP3d_tomobar,
    _calc_output_dim_CGLS3d_tomobar,
    _calc_output_dim_FBP2d_astra,
    _calc_output_dim_FBP3d_tomobar,
    _calc_output_dim_FISTA3d_tomobar,
    _calc_output_dim_LPRec3d_tomobar,
    _calc_output_dim_SIRT3d_tomobar,
)
from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.recon.algorithm import (
    ADMM3d_tomobar,
    CGLS3d_tomobar,
    FBP3d_tomobar,
    FISTA3d_tomobar,
    LPRec3d_tomobar,
    OSEM3d_tomobar,
    SIRT3d_tomobar,
)
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("detectorX", [64, 65, 96, 129])
@pytest.mark.parametrize("padding_detx", [False, True, 7])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("non_c_contiguous", [False, True])
@pytest.mark.parametrize(
    "recon_size,recon_mask_radius", [(None, 0.8), (32, None), (192, 0.8)]
)
def test_recon_FBP3d_tomobar_memoryhook(
    detectorX,
    padding_detx,
    dtype,
    non_c_contiguous,
    recon_size,
    recon_mask_radius,
    ensure_clean_memory,
):
    projections, slices = 180, 3
    shape = (projections, slices, detectorX)
    kwargs = dict(
        angles=np.linspace(0, np.pi, projections, endpoint=False),
        detector_pad=padding_detx,
        recon_size=recon_size,
        recon_mask_radius=recon_mask_radius,
    )
    warm = cp.ones(shape, dtype=dtype)
    result = FBP3d_tomobar(warm, **kwargs)
    cp.cuda.get_current_stream().synchronize()
    del warm, result
    cp.fft.config.get_plan_cache().clear()

    hook = MaxMemoryHook()
    pool = cp.cuda.MemoryPool()
    with cp.cuda.using_allocator(pool.malloc):
        with hook:
            if non_c_contiguous:
                data = cp.ones((projections, detectorX, slices), dtype=dtype).swapaxes(
                    1, 2
                )
            else:
                data = cp.ones(shape, dtype=dtype)
            result = FBP3d_tomobar(data, **kwargs)
            cp.cuda.get_current_stream().synchronize()
            output_size = detectorX if recon_size is None else recon_size
            assert result.shape == (output_size, slices, output_size)
            assert result.dtype == cp.float32
            assert result.flags.c_contiguous
            del data, result
        cp.fft.config.get_plan_cache().clear()
        pool.free_all_blocks()

    per_slice, fixed = _calc_memory_bytes_FBP3d_tomobar(
        (projections, detectorX), np.dtype(dtype), **kwargs
    )
    # The hook measures CuPy arrays and FFT workspace. ASTRA's internal device
    # allocations are outside this hook, so this verifies a lower bound on
    # total GPU memory rather than estimator tightness.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("min_mem_usage_filter_ifft2", [(False, False)])
@pytest.mark.parametrize("power_of_2_cropping", [False])
@pytest.mark.parametrize("padding_detx", [0, 10, 50, 100])
@pytest.mark.parametrize("projections", [1500, 1801, 2560])
@pytest.mark.parametrize("detX_size", [2560])
@pytest.mark.parametrize("slices", [3, 4, 5, 10, 15, 20])
@pytest.mark.parametrize("projection_angle_range", [(0, np.pi)])
def test_recon_LPRec3d_tomobar_0_pi_memoryhook(
    slices,
    detX_size,
    projections,
    projection_angle_range,
    min_mem_usage_filter_ifft2,
    padding_detx,
    power_of_2_cropping,
    ensure_clean_memory,
):
    __test_recon_LPRec3d_tomobar_memoryhook_common(
        slices,
        detX_size,
        projections,
        projection_angle_range,
        padding_detx,
        min_mem_usage_filter_ifft2,
        power_of_2_cropping,
        ensure_clean_memory,
    )


@pytest.mark.full
@pytest.mark.cupy
@pytest.mark.parametrize(
    "min_mem_usage_filter_ifft2", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("power_of_2_cropping", [False, True])
@pytest.mark.parametrize("padding_detx", [0, 10, 50, 100, 800])
@pytest.mark.parametrize("projections", [1500, 1801, 2560, 3601])
@pytest.mark.parametrize("detX_size", [2560])
@pytest.mark.parametrize("slices", [3, 4, 5, 10, 15, 20])
@pytest.mark.parametrize("projection_angle_range", [(0, np.pi)])
def test_recon_LPRec3d_tomobar_0_pi_memoryhook_full(
    slices,
    detX_size,
    projections,
    projection_angle_range,
    padding_detx,
    min_mem_usage_filter_ifft2,
    power_of_2_cropping,
    ensure_clean_memory,
):
    __test_recon_LPRec3d_tomobar_memoryhook_common(
        slices,
        detX_size,
        projections,
        projection_angle_range,
        padding_detx,
        min_mem_usage_filter_ifft2,
        power_of_2_cropping,
        ensure_clean_memory,
    )


@pytest.mark.full
@pytest.mark.cupy
@pytest.mark.parametrize(
    "min_mem_usage_filter_ifft2", [(False, False), (True, False), (True, True)]
)
@pytest.mark.parametrize("power_of_2_cropping", [False, True])
@pytest.mark.parametrize("padding_detx", [0, 10, 50, 100, 800])
@pytest.mark.parametrize("projections", [1500, 1801, 2560, 3601])
@pytest.mark.parametrize("detX_size", [2560])
@pytest.mark.parametrize("slices", [3, 4, 5, 10, 15, 20])
@pytest.mark.parametrize(
    "projection_angle_range", [(0, np.pi), (0, 2 * np.pi), (-np.pi / 2, np.pi / 2)]
)
def test_recon_LPRec3d_tomobar_memoryhook_full(
    slices,
    detX_size,
    projections,
    projection_angle_range,
    padding_detx,
    min_mem_usage_filter_ifft2,
    power_of_2_cropping,
    ensure_clean_memory,
):
    __test_recon_LPRec3d_tomobar_memoryhook_common(
        slices,
        detX_size,
        projections,
        projection_angle_range,
        padding_detx,
        min_mem_usage_filter_ifft2,
        power_of_2_cropping,
        ensure_clean_memory,
    )


def __test_recon_LPRec3d_tomobar_memoryhook_common(
    slices,
    detX_size,
    projections,
    projection_angle_range,
    padding_detx,
    min_mem_usage_filter_ifft2,
    power_of_2_cropping,
    ensure_clean_memory,
):
    angles_number = projections
    data = cp.random.random_sample((angles_number, slices, detX_size), dtype=np.float32)
    kwargs = {}
    kwargs["angles"] = np.linspace(
        projection_angle_range[0], projection_angle_range[1], data.shape[0]
    )
    kwargs["center"] = 1280
    kwargs["detector_pad"] = padding_detx
    kwargs["min_mem_usage_filter"] = min_mem_usage_filter_ifft2[0]
    kwargs["min_mem_usage_ifft2"] = min_mem_usage_filter_ifft2[1]
    kwargs["power_of_2_cropping"] = power_of_2_cropping
    kwargs["recon_size"] = detX_size
    kwargs["recon_mask_radius"] = 0.8

    hook = MaxMemoryHook()
    with hook:
        LPRec3d_tomobar(cp.copy(data), **kwargs)
    actual_mem_peak = hook.max_mem

    try:
        query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "LPRec3d_tomobar")
        estimated_mem_peak = query.calculate_memory_bytes_for_slices(
            data.shape, data.dtype, **kwargs
        )
    except cp.cuda.memory.OutOfMemoryError:
        pytest.skip("Not enough GPU memory to estimate memory peak")

    assert actual_mem_peak * 0.99 <= estimated_mem_peak
    assert estimated_mem_peak <= actual_mem_peak * 1.2


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3, 5])
@pytest.mark.parametrize("recon_size_it", [2560])
def test_recon_SIRT3d_tomobar_memoryhook(slices, recon_size_it, ensure_clean_memory):
    data = cp.random.random_sample((1801, slices, 2560), dtype=np.float32)
    kwargs = {}
    kwargs["recon_size"] = recon_size_it

    hook = MaxMemoryHook()
    with hook:
        recon_data = SIRT3d_tomobar(
            cp.copy(data),
            np.linspace(0.0 * np.pi / 180.0, 180.0 * np.pi / 180.0, data.shape[0]),
            1200,
            recon_size=recon_size_it,
            iterations=2,
            nonnegativity=True,
        )

    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "SIRT3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype, **kwargs
    )
    # CuPy hooks exclude ASTRA internals. The estimate also reserves projector
    # workspace, so this checks a lower bound rather than total-memory tightness.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3])
@pytest.mark.parametrize("recon_size_it", [2560])
def test_recon_SIRT3d_tomobar_autopad_memoryhook(
    slices, recon_size_it, ensure_clean_memory
):
    angles_tot = 901
    det_size = 2560
    data = cp.random.random_sample((angles_tot, slices, det_size), dtype=np.float32)
    kwargs = {}
    kwargs["recon_size"] = recon_size_it
    kwargs["detector_pad"] = True

    hook = MaxMemoryHook()
    with hook:
        recon_data = SIRT3d_tomobar(
            cp.copy(data),
            np.linspace(0.0 * np.pi / 180.0, 180.0 * np.pi / 180.0, data.shape[0]),
            center=1200,
            detector_pad=True,
            recon_size=recon_size_it,
            iterations=2,
            nonnegativity=True,
        )

    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "SIRT3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype, **kwargs
    )
    # CuPy hooks exclude ASTRA internals. The estimate also reserves projector
    # workspace, so this checks a lower bound rather than total-memory tightness.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [5])
@pytest.mark.parametrize("recon_size_it", [2560])
def test_recon_CGLS3d_tomobar_memoryhook(slices, recon_size_it, ensure_clean_memory):
    angles_tot = 901
    det_size = 2560
    data = cp.random.random_sample((angles_tot, slices, det_size), dtype=np.float32)
    kwargs = {}
    kwargs["recon_size"] = recon_size_it
    kwargs["detector_pad"] = False

    hook = MaxMemoryHook()
    with hook:
        recon_data = CGLS3d_tomobar(
            cp.copy(data),
            np.linspace(0.0 * np.pi / 180.0, 180.0 * np.pi / 180.0, data.shape[0]),
            center=1200,
            detector_pad=False,
            recon_size=recon_size_it,
            iterations=2,
            nonnegativity=True,
        )

    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "CGLS3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype, **kwargs
    )
    # CuPy hooks exclude ASTRA internals. Check a lower bound on total usage;
    # the estimator also includes an explicit projector workspace allowance.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3])
@pytest.mark.parametrize("recon_size_it", [2560])
def test_recon_CGLS3d_tomobar_autopad_memoryhook(
    slices, recon_size_it, ensure_clean_memory
):
    angles_tot = 901
    det_size = 2560
    data = cp.random.random_sample((angles_tot, slices, det_size), dtype=np.float32)
    kwargs = {}
    kwargs["recon_size"] = recon_size_it
    kwargs["detector_pad"] = True

    hook = MaxMemoryHook()
    with hook:
        recon_data = CGLS3d_tomobar(
            cp.copy(data),
            np.linspace(0.0 * np.pi / 180.0, 180.0 * np.pi / 180.0, data.shape[0]),
            center=1200,
            detector_pad=True,
            recon_size=recon_size_it,
            iterations=2,
            nonnegativity=True,
        )

    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "CGLS3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype, **kwargs
    )
    # CuPy hooks exclude ASTRA internals. Check a lower bound on total usage;
    # the estimator also includes an explicit projector workspace allowance.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3, 5])
@pytest.mark.parametrize("recon_size_it", [2560])
@pytest.mark.parametrize("padding", [0, 100, 200])
def test_recon_FISTA3d_tomobar_nonOS_memoryhook(
    slices, recon_size_it, padding, ensure_clean_memory
):
    angles_total = 901
    detX_size = 2560
    data = cp.random.random_sample((angles_total, slices, detX_size), dtype=np.float32)
    kwargs = dict(
        recon_size=recon_size_it,
        detector_pad=padding,
        iterations=1,
        nonnegativity=True,
        subsets_number=1,
        regularisation_iterations=2,
    )

    hook = MaxMemoryHook()
    with hook:
        recon_data = FISTA3d_tomobar(
            cp.copy(data),
            np.linspace(0, np.pi, data.shape[0]),
            center=1200,
            **kwargs,
        )

    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "FISTA3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype, **kwargs
    )
    # Include the same padding, subsets and regulariser settings in both calls.
    # CuPy hooks do not observe the additional ASTRA workspace allowance.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3, 5])
@pytest.mark.parametrize("recon_size_it", [2560])
@pytest.mark.parametrize("padding", [0, 100, 200])
def test_recon_MLEM3d_tomobar_nonOS_memoryhook(
    slices, recon_size_it, padding, ensure_clean_memory
):
    angles_total = 901
    detX_size = 2560
    data = cp.random.random_sample((angles_total, slices, detX_size), dtype=np.float32)
    kwargs = dict(
        center=1200,
        recon_size=recon_size_it,
        detector_pad=padding,
        iterations=1,
        subsets_number=1,
        regularisation_iterations=2,
        nonnegativity=True,
    )
    hook = MaxMemoryHook()
    with hook:
        recon_data = OSEM3d_tomobar(
            cp.copy(data), np.linspace(0, np.pi, data.shape[0]), **kwargs
        )
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "OSEM3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (angles_total, detX_size), data.dtype, **kwargs
    )
    # CuPy hooks exclude ASTRA internals. Both calls use the same subset count,
    # padding and regulariser settings; check the measured lower bound.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3, 5])
@pytest.mark.parametrize("recon_size_it", [2560])
@pytest.mark.parametrize("padding", [0, 100, 200])
def test_recon_OSEM3d_tomobar_memoryhook(
    slices, recon_size_it, padding, ensure_clean_memory
):
    angles_total = 901
    detX_size = 2560
    data = cp.random.random_sample((angles_total, slices, detX_size), dtype=np.float32)
    kwargs = dict(
        center=1200,
        recon_size=recon_size_it,
        detector_pad=padding,
        iterations=1,
        subsets_number=12,
        regularisation_iterations=2,
        nonnegativity=True,
    )
    hook = MaxMemoryHook()
    with hook:
        recon_data = OSEM3d_tomobar(
            cp.copy(data), np.linspace(0, np.pi, data.shape[0]), **kwargs
        )
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "OSEM3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (angles_total, detX_size), data.dtype, **kwargs
    )
    # CuPy hooks exclude ASTRA internals. Both calls use the same subset count,
    # padding and regulariser settings; check the measured lower bound.
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3, 5])
@pytest.mark.parametrize("recon_size_it", [2560])
@pytest.mark.parametrize("padding", [0, 100, 200, True])
@pytest.mark.parametrize("initialisation", ["FBP", None])
def test_recon_ADMM3d_tomobar_memoryhook(
    slices, recon_size_it, padding, initialisation, ensure_clean_memory
):
    angles_total = 901
    detX_size = 2560
    data = cp.random.random_sample((angles_total, slices, detX_size), dtype=np.float32)

    kwargs = dict(
        center=1200,
        recon_size=recon_size_it,
        iterations=1,
        regularisation_iterations=2,
        nonnegativity=True,
        detector_pad=padding,
        initialisation=initialisation,
    )
    hook = MaxMemoryHook()
    with hook:
        recon_data = ADMM3d_tomobar(
            cp.copy(data), np.linspace(0, np.pi, data.shape[0]), **kwargs
        )
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "ADMM3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (angles_total, detX_size), data.dtype, **kwargs
    )
    # ASTRA internal workspace is outside the CuPy hook. Check the measured
    # lower bound with the same warm-start, padding and data-solver settings.
    assert slices * per_slice + fixed >= hook.max_mem
    size = query.calculate_output_dims((angles_total, detX_size), **kwargs)[0]
    assert recon_data.shape == (size, slices, size)


@pytest.mark.cupy
@pytest.mark.parametrize("slices", [3, 5])
@pytest.mark.parametrize("recon_size_it", [2560])
@pytest.mark.parametrize("padding", [0, 100, 200])
def test_recon_FISTA3d_tomobar_OS_memoryhook(
    slices, recon_size_it, padding, ensure_clean_memory
):
    angles_total = 901
    detX_size = 2560

    data = cp.random.random_sample((angles_total, slices, detX_size), dtype=np.float32)
    kwargs = dict(
        recon_size=recon_size_it,
        detector_pad=padding,
        iterations=1,
        nonnegativity=True,
        subsets_number=6,
    )

    hook = MaxMemoryHook()
    with hook:
        recon_data = FISTA3d_tomobar(
            cp.copy(data),
            np.linspace(0, np.pi, data.shape[0]),
            center=1200,
            **kwargs,
        )

    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "FISTA3d_tomobar")
    per_slice, fixed = query.calculate_memory_bytes(
        (data.shape[0], data.shape[2]), data.dtype, **kwargs
    )
    # Include the same padding, subsets and regulariser settings in both calls.
    # CuPy hooks do not observe the additional ASTRA workspace allowance.
    assert slices * per_slice + fixed >= hook.max_mem


def test_FBP2d_astra_output_dim():
    # Call memory estimator to estimate memory usage
    recon_size = 300
    output_dims = _calc_output_dim_FBP2d_astra(
        non_slice_dims_shape=(10, 10),
        recon_size=recon_size,
    )
    assert output_dims == (recon_size, recon_size)


def test_FBP2d_astra_output_dims_calculator_fetches_default_param_value():
    try:
        _calc_output_dim_FBP2d_astra((1, 1), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_FBP3d_tomobar_output_dims_calculator_fetches_default_param_value():
    try:
        _calc_output_dim_FBP3d_tomobar((1, 1), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_LPRec3d_tomobar_output_dims_calculator_fetches_default_param_value():
    try:
        _calc_output_dim_LPRec3d_tomobar((1, 1), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_SIRT3d_tomobar_output_dims_calculator_fetches_default_param_value():
    try:
        _calc_output_dim_SIRT3d_tomobar((1, 1), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_CGLS3d_tomobar_output_dims_calculator_fetches_default_param_value():
    try:
        _calc_output_dim_CGLS3d_tomobar((1, 1), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")


def test_FISTA3d_tomobar_output_dims_calculator_fetches_default_param_value():
    try:
        _calc_output_dim_FISTA3d_tomobar((1, 1), **{})
    except KeyError as e:
        pytest.fail(f"Failed to get default value for {e} parameter")
