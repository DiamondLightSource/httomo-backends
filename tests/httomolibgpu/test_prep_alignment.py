"""Memory and dtype checks for projection distortion correction."""

import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.prep.alignment import distortion_correction_proj_discorpy
from .memory import MaxMemoryHook


def query():
    return MethodsDatabaseQuery(
        "httomolibgpu.prep.alignment", "distortion_correction_proj_discorpy"
    )


def check_memory(data, options, layout="C"):
    # Compile kernels before measuring live array allocations.
    distortion_correction_proj_discorpy(cp.array(data, order=layout), **options)
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(data, order=layout)
        corrected = distortion_correction_proj_discorpy(argument, **options)
        cp.cuda.Device().synchronize()
    assert cp.shares_memory(corrected, argument)
    assert corrected.dtype == data.dtype
    per_slice, fixed = query().calculate_memory_bytes(
        data.shape[-2:], data.dtype, **options
    )
    slices = data.shape[0] if data.ndim == 3 else 1
    assert slices * per_slice + fixed >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("slices", [128, 190, 256])
def test_distortion_correction_memoryhook(
    slices, dtype, distortion_correction_path, ensure_clean_memory
):
    data = cp.ones((slices, 320, 320), dtype=dtype)
    options = dict(
        metadata_path=os.path.join(distortion_correction_path, "distortion-coeffs.txt"),
        shift_xy=[0, 0],
        step_xy=[1, 1],
    )
    check_memory(data, options)


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("shape", [(17, 29), (1, 64, 128), (3, 65, 127)])
@pytest.mark.parametrize("coefficients", [1, 3, 9])
@pytest.mark.parametrize("layout", ["C", "F"])
def test_distortion_geometry_memory(
    dtype, shape, coefficients, layout, ensure_clean_memory
):
    data = cp.ones(shape, dtype=dtype)
    options = dict(
        xcenter=13.5, ycenter=8.5, list_fact=[1.0] + [0.0] * (coefficients - 1)
    )
    check_memory(data, options, layout)


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
@pytest.mark.parametrize(
    "mode",
    [
        "constant",
        "nearest",
        "grid-constant",
        "mirror",
        "reflect",
        "wrap",
        "grid-mirror",
        "grid-wrap",
    ],
)
@pytest.mark.parametrize("layout", ["C", "F"])
def test_distortion_interpolation_memory(
    dtype, order, mode, layout, ensure_clean_memory
):
    data = cp.ones((3, 17, 29), dtype=dtype)
    options = dict(xcenter=13.5, ycenter=8.5, list_fact=[1.0], order=order, mode=mode)
    check_memory(data, options, layout)
