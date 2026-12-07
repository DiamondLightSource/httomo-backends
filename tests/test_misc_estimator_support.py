"""Registered estimator contracts and parameter-dependent storage."""

import numpy as np
import pytest

from httomo_backends.methods_database.query import MethodsDatabaseQuery


def query(module, name):
    return MethodsDatabaseQuery("httomolibgpu.misc." + module, name)


def test_resampler_storage_is_float32_for_integer_input():
    q = query("morph", "data_resampler")
    per, fixed = q.calculate_memory_bytes((17, 29), np.uint16, newshape=[33, 65])
    assert per == 17 * 29 * 2 + 33 * 65 * 4
    assert fixed > 0
    assert q.calculate_output_dims((17, 29), newshape=[33, 65]) == (33, 65)


def test_average_defaults_and_disabled_operation():
    q = query("morph", "average_projection_frames")
    assert q.get_memory_gpu_params().method == "module"
    assert q.calculate_output_dims((17, 29)) == (9, 29)
    per, _ = q.calculate_memory_bytes(
        (17, 29), np.uint16, projection_averaging_factor=1
    )
    assert per == 17 * 29 * 2


def test_global_statistics_omit_cleanup_reservation():
    q = query("rescale", "rescale_to_int")
    unknown, _ = q.calculate_memory_bytes((65, 127), np.float32, bits=8)
    supplied, _ = q.calculate_memory_bytes(
        (65, 127), np.float32, bits=8, glob_stats=(0.0, 1.0, 0.0, 1)
    )
    assert unknown > supplied


def test_checker_disabled_correction_has_no_packing():
    q = query("utils", "data_checker")
    checked, _ = q.calculate_memory_bytes((65, 127), np.uint16)
    disabled, _ = q.calculate_memory_bytes((65, 127), np.uint16, infsnans_correct=False)
    assert checked > disabled


@pytest.mark.parametrize("mode", ["slinear", "cubic", "quintic", "pchip"])
def test_spline_requires_enough_grid_points(mode):
    with pytest.raises(ValueError, match="input points"):
        query("morph", "data_resampler").calculate_memory_bytes(
            (1, 1), np.float32, newshape=[2, 2], interpolation=mode
        )


@pytest.mark.parametrize("factor", [0, -1, True, 1.5])
def test_invalid_averaging_factor(factor):
    with pytest.raises(ValueError):
        query("morph", "average_projection_frames").calculate_memory_bytes(
            (17, 29), np.float32, projection_averaging_factor=factor
        )


@pytest.mark.parametrize(
    "module,name,options",
    [
        ("morph", "data_resampler", dict(newshape=[9, 11])),
        ("morph", "average_projection_frames", {}),
        ("utils", "data_checker", {}),
        ("rescale", "rescale_to_int", {}),
        ("blend", "seam_blend_stitched_data", dict(overlap=2)),
    ],
)
def test_unsupported_input_dtype(module, name, options):
    with pytest.raises(ValueError):
        query(module, name).calculate_memory_bytes((17, 29), np.int16, **options)
