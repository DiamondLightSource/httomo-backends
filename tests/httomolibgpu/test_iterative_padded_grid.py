"""Iterative padded-grid allocation bounds and requested output dimensions."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomolibgpu.recon import algorithm
from httomo_backends.methods_database.query import MethodsDatabaseQuery
from .memory import MaxMemoryHook


@pytest.mark.cupy
@pytest.mark.parametrize("method", ["SIRT", "CGLS", "FISTA", "ADMM", "OSEM"])
@pytest.mark.parametrize("padding", [False, 3, True])
@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
@pytest.mark.parametrize("layout", ["C", "F"])
@pytest.mark.parametrize("size", [None, 12, 40])
def test_padded_working_volume_memory(
    method, padding, dtype, layout, size, ensure_clean_memory
):
    shape = (16, 3, 17)
    data = cp.ones(shape, dtype=dtype)
    angles = np.linspace(0, np.pi, shape[0], endpoint=False)
    options = dict(
        detector_pad=padding,
        recon_size=size,
        iterations=2,
        recon_mask_radius=2.0,
        nonnegativity=True,
    )
    if method in ("FISTA", "OSEM"):
        options["subsets_number"] = 3
    if method in ("FISTA", "ADMM", "OSEM"):
        options.update(regularisation_parameter=1e-4, regularisation_iterations=3)
    function = getattr(algorithm, method + "3d_tomobar")
    hook = MaxMemoryHook()
    with hook:
        result = function(cp.array(data, order=layout), angles, **options)
        cp.cuda.Device().synchronize()
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", method + "3d_tomobar")
    per, fixed = query.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), **options
    )
    assert shape[1] * per + fixed >= hook.max_mem
    returned = shape[2] if size is None else size
    assert query.calculate_output_dims((shape[0], shape[2]), **options) == (
        returned,
        returned,
    )
    assert result.shape == (returned, 3, returned)
    assert result.dtype == cp.float32
    assert result.flags.c_contiguous


@pytest.mark.cupy
@pytest.mark.parametrize("initialisation", ["FBP", "CGLS", "SIRT"])
@pytest.mark.parametrize("solver", ["cg", "linearised"])
@pytest.mark.parametrize("fidelity", ["LS", "PWLS", "SWLS"])
def test_admm_full_grid_warm_start_memory(
    initialisation, solver, fidelity, ensure_clean_memory
):
    data = cp.ones((16, 3, 17), dtype=cp.float32)
    angles = np.linspace(0, np.pi, 16, endpoint=False)
    options = dict(
        detector_pad=True,
        recon_size=12,
        initialisation=initialisation,
        data_solver=solver,
        iterations=2,
        regularisation_iterations=3,
        regularisation_parameter=1e-4,
    )
    options["data_fidelity"] = fidelity
    if fidelity != "LS":
        options["weights"] = np.ones(data.shape, dtype=np.float64)
    hook = MaxMemoryHook()
    with hook:
        result = algorithm.ADMM3d_tomobar(cp.copy(data), angles, **options)
        cp.cuda.Device().synchronize()
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "ADMM3d_tomobar")
    per, fixed = query.calculate_memory_bytes((16, 17), data.dtype, **options)
    assert 3 * per + fixed >= hook.max_mem
    assert query.calculate_output_dims((16, 17), **options) == (12, 12)
    assert result.shape == (12, 3, 12)
