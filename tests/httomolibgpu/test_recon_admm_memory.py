"""Registered ADMM estimates cover data solvers, weights and warm starts."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.recon.algorithm import ADMM3d_tomobar

from .memory import MaxMemoryHook


def estimate(shape, dtype=np.float32, **options):
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "ADMM3d_tomobar")
    assert query.get_memory_gpu_params().method == "module"
    per_slice, fixed = query.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), **options
    )
    return shape[1] * per_slice + fixed


def test_default_solver_is_cg():
    shape = (65, 3, 64)
    assert estimate(shape) == estimate(shape, data_solver="cg")
    assert estimate(shape) > estimate(
        shape, data_solver="linearised", lipschitz_constant=1000
    )


def test_storage_dtype_changes_only_original_input():
    shape = (65, 3, 64)
    assert estimate(shape) - estimate(shape, np.uint16) == np.prod(shape) * 2


@pytest.mark.parametrize("initialisation", ["FBP", "SIRT", "CGLS"])
@pytest.mark.parametrize("padding", [8, True])
def test_padded_warm_start_preserves_requested_output(initialisation, padding):
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "ADMM3d_tomobar")
    # Warm starts use the padded working grid, then return the requested crop.
    assert query.calculate_output_dims(
        (65, 64), recon_size=32, detector_pad=padding, initialisation=initialisation
    ) == (32, 32)
    assert query.calculate_output_dims(
        (65, 64), recon_size=32, detector_pad=padding
    ) == (32, 32)
    assert query.calculate_output_dims(
        (65, 64), recon_size=32, initialisation=initialisation
    ) == (32, 32)
    shape = (65, 3, 64)
    assert estimate(
        shape, recon_size=32, detector_pad=padding, initialisation=initialisation
    ) > estimate(shape, recon_size=32, initialisation=initialisation)


def test_host_weights_require_owned_storage_and_swls_reductions():
    shape = (65, 3, 64)
    weights = np.ones(shape, dtype=np.float64)
    assert (
        estimate(shape, data_fidelity="SWLS", weights=weights)
        > estimate(shape, data_fidelity="PWLS", weights=weights)
        > estimate(shape)
    )


def test_power_method_is_omitted_with_supplied_lipschitz_constant():
    # Use a projection-heavy case with no regularisation to expose setup cost.
    shape = (1024, 3, 32)
    assert estimate(
        shape, data_solver="linearised", regularisation_parameter=0
    ) > estimate(
        shape,
        data_solver="linearised",
        regularisation_parameter=0,
        lipschitz_constant=1000,
    )


def test_half_precision_and_disabled_regulariser_workspace():
    shape = (65, 3, 64)
    assert estimate(
        shape, regularisation_type="TGV", regularisation_half_precision=False
    ) > estimate(shape, regularisation_type="TGV")
    assert estimate(shape, regularisation_type="TGV") > estimate(
        shape, regularisation_type="TGV", regularisation_parameter=0
    )


def test_iteration_counts_do_not_multiply_workspaces():
    shape = (65, 3, 64)
    assert estimate(
        shape, iterations=1, cg_iterations=1, regularisation_iterations=1
    ) == estimate(shape, iterations=20, cg_iterations=50, regularisation_iterations=40)


@pytest.mark.parametrize(
    "options",
    [
        {"data_solver": "bad"},
        {"data_fidelity": "bad"},
        {"data_fidelity": "PWLS"},
        {"initialisation": "bad"},
    ],
)
def test_unsupported_or_incomplete_options(options):
    with pytest.raises(ValueError):
        estimate((65, 3, 64), **options)


def check_peak(dtype, options, weight_location=None, strided=False, shape=(65, 3, 64)):
    data = cp.ones(shape, dtype=dtype)
    angles = np.linspace(0, np.pi, shape[0], endpoint=False)
    kwargs = dict(
        iterations=2,
        cg_iterations=3,
        cg_tolerance=0,
        regularisation_iterations=2,
        **options,
    )
    host_weights = np.ones(shape, dtype=np.float64)
    warm_kwargs = dict(kwargs)
    if weight_location:
        warm_kwargs["weights"] = (
            cp.asarray(host_weights) if weight_location == "gpu" else host_weights
        )
    warm = ADMM3d_tomobar(data, angles, **warm_kwargs)
    del warm, warm_kwargs
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(data, order="F" if strided else "C")
        if weight_location:
            kwargs["weights"] = (
                cp.asarray(host_weights) if weight_location == "gpu" else host_weights
            )
        result = ADMM3d_tomobar(argument, angles, **kwargs)
        cp.cuda.Device().synchronize()
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "ADMM3d_tomobar")
    size = query.calculate_output_dims((shape[0], shape[2]), **kwargs)[0]
    assert result.shape == (size, shape[1], size)
    assert result.flags.c_contiguous
    assert result.dtype == cp.float32
    # ASTRA's internal allocations are outside this hook. The estimate reserves
    # extra projector workspace and is checked against this measured lower bound.
    assert estimate(shape, dtype, **kwargs) >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("solver", ["cg", "linearised"])
@pytest.mark.parametrize("fidelity", ["LS", "PWLS", "SWLS"])
def test_data_solver_and_fidelity_peaks(dtype, solver, fidelity, ensure_clean_memory):
    check_peak(
        dtype,
        dict(data_solver=solver, data_fidelity=fidelity),
        "gpu" if fidelity != "LS" else None,
    )


REGULARISERS = [
    (method, half)
    for method in ("ROF_TV", "PD_TV", "SB_TV", "FGP_TV", "TGV", "NDF")
    for half in (True, False)
    if method != "NDF" or not half
]


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("method,half", REGULARISERS)
def test_regulariser_peaks(dtype, method, half, ensure_clean_memory):
    # Two outer iterations exercise PD-TV's cached duals, not only first setup.
    check_peak(
        dtype, dict(regularisation_type=method, regularisation_half_precision=half)
    )


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize(
    "options,location,strided",
    [
        pytest.param(
            dict(initialisation="FBP", detector_pad=8, recon_size=32),
            None,
            False,
            id="fbp-padded-warm-start",
        ),
        pytest.param(
            dict(initialisation="CGLS", detector_pad=8, recon_size=32),
            None,
            False,
            id="cgls-padded-warm-start",
        ),
        pytest.param(
            dict(initialisation="SIRT", detector_pad=True, recon_size=32),
            None,
            False,
            id="sirt-auto-padded-warm-start",
        ),
        pytest.param(
            dict(initialisation="FBP", recon_size=32), None, False, id="fbp-small-grid"
        ),
        pytest.param(
            dict(detector_pad=True, recon_size=32),
            None,
            False,
            id="cold-auto-padded-small-grid",
        ),
        pytest.param(
            dict(
                data_solver="linearised",
                lipschitz_constant=1000,
                regularisation_parameter=0,
                recon_mask_radius=None,
            ),
            None,
            True,
            id="strided-without-regularisation-or-mask",
        ),
        pytest.param(
            dict(
                data_fidelity="SWLS",
                data_solver="linearised",
                beta_swls=0,
                detector_pad=8,
                nonnegativity=True,
            ),
            "host",
            True,
            id="host-weights-padded-swls",
        ),
        pytest.param(
            dict(initialisation="FBP", data_fidelity="SWLS", detector_pad=8),
            "gpu",
            False,
            id="weighted-warm-start",
        ),
    ],
)
def test_preparation_and_warm_start_peaks(
    dtype, options, location, strided, ensure_clean_memory
):
    check_peak(dtype, options, location, strided)


@pytest.mark.cupy
def test_gpu_weights_reserve_original_storage_in_addition_to_owned_copy(
    ensure_clean_memory,
):
    shape = (65, 3, 64)
    host = np.ones(shape, dtype=np.float64)
    device = cp.asarray(host)
    assert (
        estimate(shape, data_fidelity="PWLS", weights=device)
        - estimate(shape, data_fidelity="PWLS", weights=host)
        == host.nbytes
    )


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("solver", ["cg", "linearised"])
@pytest.mark.parametrize("shape", [(65, 1, 64), (512, 3, 32), (32, 3, 128)])
def test_single_row_and_projection_volume_balance(
    shape, dtype, solver, ensure_clean_memory
):
    check_peak(dtype, dict(data_solver=solver, regularisation_parameter=0), shape=shape)
