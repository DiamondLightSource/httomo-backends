"""Registered FISTA estimates cover subsets and native regulariser workspaces."""

import numpy as np
import pytest

cp = pytest.importorskip("cupy")
pytest.importorskip("httomolibgpu")

from httomo_backends.methods_database.query import MethodsDatabaseQuery
from httomolibgpu.recon.algorithm import FISTA3d_tomobar

from .memory import MaxMemoryHook


def estimate(shape, dtype=np.float32, **options):
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "FISTA3d_tomobar")
    assert query.get_memory_gpu_params().method == "module"
    per_slice, fixed = query.calculate_memory_bytes(
        (shape[0], shape[2]), np.dtype(dtype), **options
    )
    return shape[1] * per_slice + fixed


def test_input_dtype_changes_only_original_storage():
    shape = (128, 4, 128)
    assert estimate(shape) - estimate(shape, np.uint16) == np.prod(shape) * 2


def test_smaller_output_retains_padded_working_grid_memory():
    shape = (128, 4, 128)
    # Both requests solve on the same padded grid; the solver dominates the peak.
    assert estimate(shape, recon_size=64, detector_pad=True) == estimate(
        shape, detector_pad=True
    )
    assert estimate(shape, recon_size=64) < estimate(shape)


@pytest.mark.parametrize("recon_size", [None, 256])
def test_padding_memory_follows_working_grid(recon_size):
    values = [
        estimate((128, 4, 128), detector_pad=pad, recon_size=recon_size)
        for pad in (4, 8, 12)
    ]
    first_growth = values[1] - values[0]
    second_growth = values[2] - values[1]
    assert first_growth > 0
    if recon_size is None:
        # The working volume grows quadratically with padded detector width.
        assert second_growth > first_growth
    else:
        # A larger requested grid stays fixed: only projection buffers grow.
        assert second_growth == first_growth


def test_subset_count_controls_largest_scratch_without_replicating_data():
    # View counts are not divisible by either subset count. Both have the same
    # largest subset (3 views), while all 17 prepared views remain resident.
    assert estimate((17, 3, 64), subsets_number=6) == estimate(
        (17, 3, 64), subsets_number=7
    )
    assert estimate((17, 3, 64), subsets_number=1) > estimate(
        (17, 3, 64), subsets_number=6
    )


@pytest.mark.parametrize("method", ["ROF_TV", "PD_TV", "SB_TV", "FGP_TV", "TGV"])
def test_half_precision_reduces_regulariser_workspace(method):
    shape = (128, 4, 128)
    assert estimate(
        shape, regularisation_type=method, regularisation_half_precision=True
    ) < estimate(shape, regularisation_type=method, regularisation_half_precision=False)


def test_disabled_regulariser_omits_method_and_precision_workspace():
    shape = (128, 4, 128)
    disabled = estimate(shape, regularisation_parameter=0)
    assert disabled == estimate(
        shape,
        regularisation_parameter=0,
        regularisation_type="TGV",
        regularisation_half_precision=False,
    )
    assert disabled < estimate(shape)


def test_mask_is_shared_across_rows():
    differences = [
        estimate((128, rows, 128)) - estimate((128, rows, 128), recon_mask_radius=None)
        for rows in (1, 4)
    ]
    assert differences[0] == differences[1] > 0


def test_iteration_counts_reuse_workspace():
    assert estimate(
        (128, 4, 128), iterations=1, regularisation_iterations=1
    ) == estimate((128, 4, 128), iterations=20, regularisation_iterations=50)


@pytest.mark.parametrize("subsets", [0, 129, True, 1.5])
def test_invalid_subset_counts_are_rejected(subsets):
    with pytest.raises(ValueError, match="subsets_number"):
        estimate((128, 4, 128), subsets_number=subsets)


def test_weighted_fidelity_is_not_supported_by_wrapper():
    with pytest.raises(ValueError, match="LS"):
        estimate((128, 4, 128), data_fidelity="PWLS")


def test_ndf_requires_full_precision():
    with pytest.raises(ValueError, match="half_precision"):
        estimate((128, 4, 128), regularisation_type="NDF")


REGULARISERS = [
    (method, half)
    for method in ("ROF_TV", "PD_TV", "SB_TV", "FGP_TV", "TGV", "NDF")
    for half in (True, False)
    if method != "NDF" or not half
]


def check_peak(shape, dtype, options, noncontiguous=False):
    data = cp.ones(shape, dtype=dtype)
    angles = np.linspace(0, np.pi, shape[0], endpoint=False)
    kwargs = {"iterations": 2, "regularisation_iterations": 2, **options}
    warm = FISTA3d_tomobar(data, angles, **kwargs)
    del warm
    cp.get_default_memory_pool().free_all_blocks()
    hook = MaxMemoryHook()
    with hook:
        argument = cp.array(data, order="F" if noncontiguous else "C")
        result = FISTA3d_tomobar(argument, angles, **kwargs)
        cp.cuda.Device().synchronize()
    size = kwargs.get("recon_size", shape[2])
    assert result.shape == (size, shape[1], size)
    assert result.dtype == cp.float32
    assert result.flags.c_contiguous
    # ASTRA internals are not visible to this hook; only validate a lower bound
    # on total GPU usage, not tightness of the extra ASTRA workspace allowance.
    assert estimate(shape, dtype, **kwargs) >= hook.max_mem


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("method,half", REGULARISERS)
def test_regulariser_peak(dtype, method, half, ensure_clean_memory):
    check_peak(
        (128, 4, 128),
        dtype,
        dict(regularisation_type=method, regularisation_half_precision=half),
    )


@pytest.mark.cupy
@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize(
    "shape,options,strided",
    [
        pytest.param((128, 4, 128), {"subsets_number": 1}, False, id="full-data"),
        pytest.param(
            (129, 3, 127),
            {"subsets_number": 7, "detector_pad": 5},
            True,
            id="uneven-subsets-strided",
        ),
        pytest.param(
            (128, 4, 128),
            {"detector_pad": True, "recon_size": 64},
            False,
            id="padded-small-grid",
        ),
        pytest.param(
            (128, 4, 128),
            {"regularisation_parameter": 0},
            False,
            id="disabled-regularisation",
        ),
        pytest.param(
            (128, 4, 128),
            {
                "regularisation_parameter": 0,
                "nonnegativity": False,
                "recon_mask_radius": None,
            },
            False,
            id="without-constraints-or-mask",
        ),
        pytest.param((64, 1, 128), {}, False, id="single-row"),
        pytest.param(
            (512, 3, 64),
            {"regularisation_parameter": 0, "subsets_number": 1},
            False,
            id="projection-dominated-power-method",
        ),
        pytest.param(
            (32, 3, 256),
            {"regularisation_parameter": 0},
            False,
            id="volume-dominated-power-method",
        ),
    ],
)
def test_geometry_and_disabled_regularisation_peak(
    shape, dtype, options, strided, ensure_clean_memory
):
    check_peak(shape, dtype, options, strided)
