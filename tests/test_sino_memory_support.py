"""Signed-overlap output dimensions and array-memory planning contracts."""

import numpy as np
import pytest

from httomo_backends.methods_database.query import MethodsDatabaseQuery


def query():
    return MethodsDatabaseQuery("httomolibgpu.misc.morph", "sino_360_to_180")


@pytest.mark.parametrize(
    "overlap,normalized",
    [
        (0, 0),
        (0.5, 0),
        (1, 2),
        (3, 4),
        (3.5, 4),
        (4.5, 4),
        (5.5, 6),
        (-0.5, 0),
        (-1, 0),
        (-1.5, -2),
        (-3, -2),
        (-3.5, -4),
        (-4.5, -4),
        (-5.5, -6),
        (-63, -62),
    ],
)
def test_overlap_rounding_matches_equivalent_even_integer(overlap, normalized):
    q = query()
    assert q.calculate_memory_bytes(
        (65, 64), np.dtype(np.float32), overlap=overlap
    ) == q.calculate_memory_bytes((65, 64), np.dtype(np.float32), overlap=normalized)
    assert q.calculate_output_dims((65, 64), overlap=overlap) == (
        32,
        128 - min(normalized, 0),
    )


@pytest.mark.parametrize("dtype", [np.float32, np.uint16])
@pytest.mark.parametrize("overlap", [0, 2, 60, -2, -30, -60, -62])
def test_estimate_covers_input_and_returned_storage(dtype, overlap):
    q = query()
    per_slice, fixed = q.calculate_memory_bytes(
        (65, 64), np.dtype(dtype), overlap=overlap
    )
    out_views, out_width = q.calculate_output_dims((65, 64), overlap=overlap)
    assert per_slice >= (65 * 64 + out_views * out_width) * np.dtype(dtype).itemsize
    assert fixed > 0
    assert q.calculate_memory_bytes(
        (65, 64), np.dtype(dtype), overlap=overlap, side="right"
    ) == (per_slice, fixed)


def test_discarded_odd_projection_remains_in_original_storage():
    q = query()
    even, fixed_even = q.calculate_memory_bytes((64, 64), np.dtype(np.uint16))
    odd, fixed_odd = q.calculate_memory_bytes((65, 64), np.dtype(np.uint16))
    assert odd - even == 64 * 2
    assert fixed_even == fixed_odd
    assert q.calculate_output_dims((64, 64)) == q.calculate_output_dims((65, 64))


def test_uint16_blending_uses_float32_temporaries():
    q = query()
    # A wide overlap makes blending the peak. Its float32 intermediates do not
    # halve when the input/output storage changes from float32 to uint16.
    f32, _ = q.calculate_memory_bytes((65, 64), np.dtype(np.float32), overlap=60)
    u16, _ = q.calculate_memory_bytes((65, 64), np.dtype(np.uint16), overlap=60)
    assert u16 > f32 / 2


def test_zero_overlap_has_no_blending_or_final_padding_workspace():
    q = query()
    zero, _ = q.calculate_memory_bytes((65, 64), np.dtype(np.float32), overlap=0)
    positive, _ = q.calculate_memory_bytes((65, 64), np.dtype(np.float32), overlap=2)
    assert zero < positive


@pytest.mark.parametrize(
    "options",
    [
        {"overlap": 64},
        {"overlap": -64},
        {"overlap": 63},
        {"overlap": np.nan},
        {"overlap": np.inf},
        {"overlap": True},
        {"overlap": "2"},
        {"side": "centre"},
    ],
)
def test_invalid_overlap_or_side_rejected_consistently(options):
    q = query()
    with pytest.raises(ValueError):
        q.calculate_memory_bytes((65, 64), np.dtype(np.float32), **options)
    with pytest.raises(ValueError):
        q.calculate_output_dims((65, 64), **options)


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int32])
def test_unsupported_dtype_rejected(dtype):
    with pytest.raises(ValueError, match="float32 or uint16"):
        query().calculate_memory_bytes((65, 64), np.dtype(dtype))
