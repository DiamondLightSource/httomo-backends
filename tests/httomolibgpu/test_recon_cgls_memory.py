"""CGLS memory estimates through HTTomo's registered query interface."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.recon.algorithm import CGLS3d_tomobar

from .memory import MaxMemoryHook


def estimate(shape, dtype, **options):
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "CGLS3d_tomobar")
    assert query.get_memory_gpu_params().method == "module"
    per_slice, fixed = query.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), **options
    )
    return shape[1] * per_slice + fixed


def test_storage_dtype_changes_only_original_input_reservation():
    shape = (256, 8, 256)
    assert estimate(shape, np.float32) - estimate(shape, np.uint16) == (
        np.prod(shape) * 2
    )


@pytest.mark.parametrize("recon_size", [128, 512])
def test_padding_memory_follows_working_grid(recon_size):
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "CGLS3d_tomobar")
    estimates = [
        query.calculate_memory_bytes(
            (256, 256), np.dtype(np.float32), detector_pad=pad, recon_size=recon_size
        )
        for pad in (4, 8, 12)
    ]
    first_growth = estimates[1][0] - estimates[0][0]
    second_growth = estimates[2][0] - estimates[1][0]
    assert first_growth > 0
    if recon_size == 128:
        # Padding controls the working grid: volumes and the mask grow with it.
        assert second_growth > first_growth
        assert estimates[0][1] < estimates[1][1] < estimates[2][1]
    else:
        # A requested grid larger than every padded detector keeps volumes fixed.
        assert second_growth == first_growth
        assert len({fixed for _, fixed in estimates}) == 1
    assert query.calculate_output_dims(
        (256, 256), recon_size=recon_size, detector_pad=12
    ) == (recon_size, recon_size)


def test_smaller_reconstruction_reduces_memory_with_same_projections():
    assert estimate((256, 8, 256), np.float32, recon_size=128) < estimate(
        (256, 8, 256), np.float32
    )


def test_mask_plane_is_fixed_overhead_shared_across_rows():
    difference = []
    for rows in (1, 8):
        shape = (256, rows, 256)
        difference.append(
            estimate(shape, np.float32)
            - estimate(shape, np.float32, recon_mask_radius=None)
        )
    assert difference[0] == difference[1] > 0


def test_iterations_do_not_multiply_workspace():
    assert estimate((256, 8, 256), np.float32, iterations=1) == estimate(
        (256, 8, 256), np.float32, iterations=300
    )


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize(
    "shape, options, noncontiguous",
    [
        pytest.param((256, 8, 256), {}, False, id="defaults"),
        pytest.param((512, 3, 64), {}, False, id="projection-dominated"),
        pytest.param((32, 3, 256), {}, False, id="volume-dominated"),
        pytest.param((256, 8, 256), {"recon_size": 128}, False, id="smaller-grid"),
        pytest.param((256, 8, 256), {"detector_pad": 16}, False, id="padding"),
        pytest.param((256, 8, 256), {"detector_pad": True}, False, id="auto-padding"),
        pytest.param(
            (257, 3, 255),
            {"recon_size": 127, "detector_pad": True},
            True,
            id="odd-strided-input",
        ),
        pytest.param((64, 1, 256), {"iterations": 1}, False, id="single-row-mask"),
        pytest.param(
            (256, 8, 256),
            {"recon_mask_radius": None, "nonnegativity": False, "iterations": 4},
            False,
            id="without-mask-or-constraints",
        ),
    ],
)
def test_registered_cgls_estimator_covers_cupy_peak(
    shape, dtype, options, noncontiguous, ensure_clean_memory
):
    data = cp.ones(shape, dtype=dtype)
    kwargs = {"iterations": 2, **options}
    angles = np.linspace(0, np.pi, shape[0], endpoint=False)
    warm = CGLS3d_tomobar(data, angles, **kwargs)
    del warm
    cp.get_default_memory_pool().free_all_blocks()

    hook = MaxMemoryHook()
    with hook:
        # Allocate and measure the caller's input as well as solver storage.
        # A Fortran-order input exercises layout packing without overallocating
        # a larger parent array that the shape-only estimator cannot see.
        argument = cp.array(data, order="F" if noncontiguous else "C")
        result = CGLS3d_tomobar(argument, angles, **kwargs)
        cp.cuda.Device().synchronize()

    predicted = estimate(shape, dtype, **kwargs)
    expected_size = kwargs.get("recon_size", shape[2])
    assert result.shape == (expected_size, shape[1], expected_size)
    assert result.dtype == cp.float32
    assert result.flags.c_contiguous
    # ASTRA's internal device allocations are outside this hook. Its explicit
    # allowance in the estimator cannot be validated by a CuPy upper-ratio test.
    assert predicted >= hook.max_mem
