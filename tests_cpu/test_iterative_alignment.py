"""Alignment registration and coarse memory planning do not require CUDA."""

import numpy as np
import pytest

from httomo_backends.methods_database.query import MethodsDatabaseQuery, Pattern
from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.recon._iterative_alignment import (
    alignment_output_dims,
    estimate_alignment_memory,
)
from httomo_backends.scripts import validate_api
from httomo_backends.scripts.yaml_templates_generator import build_method_template


def test_alignment_is_registered_as_gpu_reconstruction():
    query = MethodsDatabaseQuery("httomolibgpu.recon.algorithm", "iterative_alignment")
    assert query.get_pattern() == Pattern.sinogram
    assert query.get_implementation() == "gpu_cupy"
    assert query.get_output_dims_change() is True
    assert query.save_result_default() is True
    assert query.padding() is False
    assert query.get_memory_gpu_params().method == "module"
    assert query.swap_dims_on_output() is False
    assert (
        "httomolibgpu.recon.algorithm.iterative_alignment"
        not in validate_api.DEFERRED_METHODS
    )


def test_alignment_template_has_no_shift_or_diagnostic_side_outputs():
    def alignment(
        data,
        angles,
        center=None,
        reconstruction_method="SIRT",
        return_diagnostics=False,
    ):
        raise AssertionError("Generating a template must not run alignment")

    template = build_method_template(
        "httomolibgpu.recon.algorithm", "iterative_alignment", alignment
    )
    assert set(template) == {"method", "module_path", "parameters"}
    assert template["parameters"] == {
        "center": "${{centering.side_outputs.centre_of_rotation}}",
        "reconstruction_method": "SIRT",
        "return_diagnostics": False,
    }


@pytest.mark.parametrize(
    "method",
    ["Landweber", "SIRT", "CGLS", "FISTA", "ADMM", "OSEM", "FBP", "FBP3d_tomobar"],
)
def test_supported_solvers_produce_integer_positive_estimates(method):
    per_row, fixed = estimate_alignment_memory(
        (180, 64), np.dtype("float32"), reconstruction_method=method
    )
    assert type(per_row) is int and per_row > 0
    assert type(fixed) is int and fixed >= 64 * 1024**2


def test_solver_choice_changes_memory_allowance():
    def estimate(method):
        return estimate_alignment_memory(
            (180, 64), np.float32, reconstruction_method=method
        )[0]

    assert (
        estimate("Landweber")
        < estimate("SIRT")
        < estimate("CGLS")
        < estimate("FISTA")
        < estimate("ADMM")
    )


def test_fbp_aliases_produce_identical_memory_estimates():
    assert estimate_alignment_memory(
        (180, 64), np.float32, reconstruction_method="FBP"
    ) == estimate_alignment_memory(
        (180, 64), np.float32, reconstruction_method="FBP3d_tomobar"
    )


def test_default_solver_is_sirt_and_uint16_keeps_float32_working_storage():
    default = estimate_alignment_memory((180, 64), np.float32)
    assert default == estimate_alignment_memory(
        (180, 64), np.float32, reconstruction_method="SIRT"
    )
    uint16, _ = estimate_alignment_memory((180, 64), np.uint16)
    # Only the retained source shrinks; reconstruction/registration stay float32.
    assert default[0] - uint16 == 180 * 64 * (4 - 2) * 3 // 2


@pytest.mark.parametrize("padding", [True, 12])
def test_padding_increases_workspace_without_enlarging_returned_image(padding):
    baseline = estimate_alignment_memory((180, 64), np.float32)[0]
    padded = estimate_alignment_memory((180, 64), np.float32, detector_pad=padding)[0]
    assert padded > baseline
    assert alignment_output_dims((180, 64), detector_pad=padding) == (64, 64)


def test_explicit_padding_and_automatic_padding_agree():
    # The wrapper's automatic policy gives 20 pixels per side for width 64.
    assert estimate_alignment_memory(
        (180, 64), np.float32, detector_pad=True
    ) == estimate_alignment_memory((180, 64), np.float32, detector_pad=20)


def test_requested_output_and_working_grid_are_separate():
    assert alignment_output_dims((180, 64), recon_size=32) == (32, 32)
    small = estimate_alignment_memory(
        (180, 64), np.float32, recon_size=32, detector_pad=12
    )[0]
    large = estimate_alignment_memory(
        (180, 64), np.float32, recon_size=64, detector_pad=12
    )[0]
    larger_grid = estimate_alignment_memory(
        (180, 64), np.float32, recon_size=128, detector_pad=12
    )[0]
    assert small < large < larger_grid


def test_more_views_and_larger_images_increase_memory():
    baseline = estimate_alignment_memory((90, 32), np.float32)[0]
    assert estimate_alignment_memory((180, 32), np.float32)[0] > baseline
    assert estimate_alignment_memory((90, 64), np.float32)[0] > baseline


def test_iterations_and_subset_count_do_not_multiply_peak_storage():
    baseline = estimate_alignment_memory(
        (180, 64), np.float32, reconstruction_method="FISTA"
    )
    assert baseline == estimate_alignment_memory(
        (180, 64),
        np.float32,
        reconstruction_method="FISTA",
        iterations=100,
        reconstruction_iterations=50,
        final_reconstruction_iterations=100,
        subsets_number=6,
        return_diagnostics=True,
    )


@pytest.mark.parametrize(
    "controls",
    [{"regularisation": object()}, {"solver_options": {"regularisation": object()}}],
)
def test_regularisation_gets_extra_volume_allowance(controls):
    baseline = estimate_alignment_memory((180, 64), np.float32)[0]
    assert estimate_alignment_memory((180, 64), np.float32, **controls)[0] > baseline


@pytest.mark.parametrize(
    "controls,match",
    [
        ({"reconstruction_method": "unsupported"}, "reconstruction_method"),
        ({"detector_pad": -1}, "detector_pad"),
        ({"detector_pad": 1.5}, "detector_pad"),
        ({"recon_size": 0}, "recon_size"),
        ({"recon_size": True}, "recon_size"),
    ],
)
def test_invalid_memory_controls_fail_clearly(controls, match):
    with pytest.raises(ValueError, match=match):
        estimate_alignment_memory((180, 64), np.float32, **controls)
