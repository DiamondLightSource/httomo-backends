"""Projection storage, coefficient sources and interpolation workspace."""

import numpy as np
import pytest

from httomo_backends.methods_database.query import MethodsDatabaseQuery


def query():
    return MethodsDatabaseQuery(
        "httomolibgpu.prep.alignment", "distortion_correction_proj_discorpy"
    )


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_inplace_image_storage(dtype):
    q = query()
    assert q.get_memory_gpu_params().method == "module"
    per, fixed = q.calculate_memory_bytes((64, 128), dtype, list_fact=[1.0])
    assert per == 64 * 128 * np.dtype(dtype).itemsize
    assert fixed >= 64 * 128 * 60
    assert (128 * per + fixed) - (per + fixed) == 127 * per


def test_polynomial_degree_increases_shared_workspace():
    q = query()
    _, small = q.calculate_memory_bytes((64, 128), np.float32, list_fact=[1.0])
    _, large = q.calculate_memory_bytes((64, 128), np.float32, list_fact=[1.0] * 9)
    assert large > small
    assert large >= (3 + 2 * 9) * 8 * 64 * 128


def test_metadata_overrides_explicit_coefficients(tmp_path):
    path = tmp_path / "coefficients.txt"
    path.write_text("xcenter = 2\nycenter = 3\n" + "factor = 1\n" * 9)
    q = query()
    expected = q.calculate_memory_bytes((64, 128), np.uint16, list_fact=[1.0] * 9)
    assert (
        q.calculate_memory_bytes(
            (64, 128), np.uint16, metadata_path=str(path), list_fact=[1.0]
        )
        == expected
    )


@pytest.mark.parametrize("mode", ["nearest", "grid-constant"])
def test_spline_padding_increases_shared_workspace(mode):
    q = query()
    _, unpadded = q.calculate_memory_bytes((17, 29), np.uint16, list_fact=[1.0])
    _, padded = q.calculate_memory_bytes(
        (17, 29), np.uint16, list_fact=[1.0], mode=mode
    )
    assert padded > unpadded


@pytest.mark.parametrize("dtype", [np.int16, np.float16, np.float64])
def test_unsupported_input(dtype):
    with pytest.raises(ValueError, match="uint16 or float32"):
        query().calculate_memory_bytes((17, 29), dtype, list_fact=[1.0])


@pytest.mark.parametrize(
    "options", [{}, {"list_fact": []}, {"list_fact": [1.0], "order": 6}]
)
def test_missing_coefficients_or_invalid_order(options):
    with pytest.raises(ValueError):
        query().calculate_memory_bytes((17, 29), np.float32, **options)
