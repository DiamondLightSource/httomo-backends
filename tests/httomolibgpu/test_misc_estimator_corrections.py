"""GPU allocation regressions for resampling, averaging, scaling and blending."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.misc.morph import data_resampler, average_projection_frames
from httomolibgpu.misc.rescale import rescale_to_int
from httomolibgpu.misc.blend import seam_blend_stitched_data
from httomolibgpu.misc.utils import data_checker
from .memory import MaxMemoryHook


def estimate(module, method, dimensions, dtype, slices, **options):
    query = MethodsDatabaseQuery("httomolibgpu.misc." + module, method)
    assert query.get_memory_gpu_params().method == "module"
    per, fixed = query.calculate_memory_bytes(dimensions, dtype, **options)
    return slices * per + fixed


@pytest.mark.cupy
@pytest.mark.parametrize(
    "mode", ["nearest", "linear", "slinear", "cubic", "quintic", "pchip"]
)
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("layout", ["C", "F"])
@pytest.mark.parametrize("slices", [1, 3])
def test_resampler_all_interpolations_memory(
    mode, dtype, axis, layout, slices, ensure_clean_memory
):
    shape = [8, 9]
    shape.insert(axis, slices)
    data = cp.ones(shape, dtype=dtype)
    options = dict(axis=axis, newshape=[9, 11], interpolation=mode)
    hook = MaxMemoryHook()
    with hook:
        result = data_resampler(cp.array(data, order=layout), **options)
        cp.cuda.Device().synchronize()
    bound = estimate("morph", "data_resampler", (8, 9), data.dtype, slices, **options)
    assert bound >= hook.max_mem
    expected_shape = [9, 11]
    expected_shape.insert(axis, slices)
    assert result.shape == tuple(expected_shape)
    assert result.dtype == cp.float32
    np.testing.assert_allclose(result.get(), 1, atol=1e-5)


@pytest.mark.cupy
@pytest.mark.parametrize("mode", ["linear", "nearest"])
@pytest.mark.parametrize("newshape", [[33, 65], [5, 7]])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_resampler_larger_workspace(mode, newshape, dtype, ensure_clean_memory):
    data = cp.ones((17, 3, 29), dtype=dtype)
    options = dict(newshape=newshape, interpolation=mode)
    hook = MaxMemoryHook()
    with hook:
        data_resampler(cp.copy(data), **options)
    assert (
        estimate("morph", "data_resampler", (17, 29), data.dtype, 3, **options)
        >= hook.max_mem
    )


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("factor", [1, 2, 3, 17, 20])
@pytest.mark.parametrize("layout", ["C", "F"])
def test_averaging_promoted_reductions(dtype, factor, layout, ensure_clean_memory):
    data = (
        cp.random.RandomState(2).random_sample((17, 3, 127), dtype=cp.float32) * 1000
    ).astype(dtype)
    hook = MaxMemoryHook()
    with hook:
        result = average_projection_frames(cp.array(data, order=layout), factor)
    options = dict(projection_averaging_factor=factor)
    assert (
        estimate(
            "morph", "average_projection_frames", (17, 127), data.dtype, 3, **options
        )
        >= hook.max_mem
    )
    source = data.get()
    expected = np.stack(
        [source[i : i + factor].mean(axis=0) for i in range(0, 17, factor)]
    ).astype(dtype)
    np.testing.assert_allclose(result.get(), expected, rtol=1e-5, atol=1e-4)
    query = MethodsDatabaseQuery("httomolibgpu.misc.morph", "average_projection_frames")
    assert query.calculate_output_dims((17, 127), **options) == (len(expected), 127)


@pytest.mark.cupy
@pytest.mark.parametrize("bits", [8, 16, 32])
@pytest.mark.parametrize("global_stats", [False, True])
@pytest.mark.parametrize("nonfinite", [False, True])
@pytest.mark.parametrize("layout", ["C", "F"])
def test_rescale_cleanup_and_statistics(
    bits, global_stats, nonfinite, layout, ensure_clean_memory
):
    data = cp.ones((65, 3, 127), dtype=cp.float32)
    if nonfinite:
        data[0, 0, :3] = cp.asarray([cp.nan, cp.inf, -cp.inf])
    options = dict(bits=bits)
    if global_stats:
        options["glob_stats"] = (0.0, 2.0, 0.0, data.size)
    hook = MaxMemoryHook()
    with hook:
        result = rescale_to_int(cp.array(data, order=layout), **options)
    assert (
        estimate("rescale", "rescale_to_int", (65, 127), data.dtype, 3, **options)
        >= hook.max_mem
    )
    assert result.dtype == np.dtype("uint" + str(bits))
    if nonfinite:
        assert bool(cp.isnan(data[0, 0, 0]))


@pytest.mark.cupy
@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.uint8, np.uint16, np.uint32]
)
@pytest.mark.parametrize("overlap", [0, 2, 50])
@pytest.mark.parametrize("layout", ["C", "F"])
def test_blend_float64_temporaries(dtype, overlap, layout, ensure_clean_memory):
    data = cp.ones((17, 3, 127), dtype=dtype)
    options = dict(overlap=overlap, seam_index=63)
    hook = MaxMemoryHook()
    with hook:
        result = seam_blend_stitched_data(cp.array(data, order=layout), **options)
    assert (
        estimate(
            "blend", "seam_blend_stitched_data", (3, 127), data.dtype, 17, **options
        )
        >= hook.max_mem
    )
    assert result.shape == (17, 3, 127 - overlap)
    assert result.dtype == data.dtype
    expected = np.ones(result.shape, dtype=dtype)
    ramp = np.linspace(0, 1, overlap)
    expected[:, :, 63 - overlap : 63] = (ramp[::-1] + ramp).astype(dtype)
    # Preserve native blending/truncation behaviour; this change estimates memory.
    np.testing.assert_array_equal(result.get(), expected)


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("correction", [False, True])
@pytest.mark.parametrize("layout", ["C", "F"])
@pytest.mark.parametrize("shape", [(1, 1, 1), (65, 3, 127)])
def test_checker_strided_packing(dtype, correction, layout, shape, ensure_clean_memory):
    data = cp.ones(shape, dtype=dtype)
    if dtype == np.float32:
        data[0, 0, 0] = cp.nan
    options = dict(infsnans_correct=correction, verbosity=False)
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(data, order=layout)
        result = data_checker(argument, **options)
    assert result is argument
    assert (
        estimate("utils", "data_checker", shape[1:], data.dtype, shape[0], **options)
        >= hook.max_mem
    )
    if dtype == np.float32 and correction:
        assert float(result[0, 0, 0]) == 0


@pytest.mark.cupy
@pytest.mark.parametrize("mode", ["slinear", "cubic", "quintic", "pchip"])
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
def test_resampler_larger_spline_construction(mode, dtype, ensure_clean_memory):
    data = cp.ones((17, 3, 29), dtype=dtype)
    options = dict(newshape=[13, 15], interpolation=mode)
    hook = MaxMemoryHook()
    with hook:
        data_resampler(cp.array(data, order="F"), **options)
    assert (
        estimate("morph", "data_resampler", (17, 29), data.dtype, 3, **options)
        >= hook.max_mem
    )
