from typing import Tuple
import math
import numpy as np

__all__ = [
    "_calc_memory_bytes_dark_flat_field_correction",
    "_calc_memory_bytes_minus_log",
]


def _calc_memory_bytes_dark_flat_field_correction(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Reserve input/output, shared calibration means and optional diagnostics.

    Calibration arrays must already be resident/accounted for by the caller;
    2D images are viewed as one-frame stacks, not copied. Means and output are
    float32 and elementwise kernels support input strides without slab packing.
    Context, compilation and unused pool blocks are outside this array estimate.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("dark_flat_field_correction requires float32 or uint16")
    pixels = math.prod(int(size) for size in non_slice_dims_shape)
    per_slice = pixels * (dtype.itemsize + np.dtype(np.float32).itemsize)
    # Keep both means plus one temporary reduction/layout plane. In particular,
    # Fortran-order calibrations can create a temporary before writing C-order
    # mean output; dark and flat reductions run sequentially and share it.
    means = 3 * pixels * np.dtype(np.float32).itemsize
    rounding = 8 * 511
    if kwargs.get("clipping_warning", False):
        # Upper/lower masks are counted sequentially, not kept together. Allow
        # one boolean slab and int64 partial counts (one per 128 input values).
        # The reduction allowance is conservative and backend dependent.
        per_slice += pixels * np.dtype(np.bool_).itemsize
        per_slice += math.ceil(pixels / 128) * np.dtype(np.int64).itemsize
        rounding = 32 * 511  # counts, percentages, predicates and pool rounding
    return int(per_slice), int(means + rounding)


def _minus_log_output_dtype(dtype):
    """Resolve standard CuPy/NumPy log-loop promotion without allocating on GPU."""
    dtype = np.dtype(dtype)
    if (
        dtype.kind not in "buifc"
        or (dtype.kind == "f" and dtype.itemsize > 8)
        or (dtype.kind == "c" and dtype.itemsize > 16)
    ):
        raise ValueError("minus_log requires a supported numeric CuPy dtype")
    # Empty input avoids numerical warnings and values-dependent promotion.
    return np.log(np.empty(0, dtype=dtype)).dtype


def _calc_memory_bytes_minus_log(non_slice_dims_shape, dtype, **kwargs):
    """Reserve original input, log temporary and separate negated output.

    Integer inputs promote to the logarithm loop's floating dtype. Ufuncs read
    arbitrary strides, so no contiguous input copy is charged. The fixed term
    bounds three allocations' rounding to CuPy's 512-byte pool unit. Context,
    compilation and unused pool blocks are outside this array-memory estimate.
    """
    dtype = np.dtype(dtype)
    output_dtype = _minus_log_output_dtype(dtype)
    pixels = math.prod(int(size) for size in non_slice_dims_shape)
    return pixels * (dtype.itemsize + 2 * output_dtype.itemsize), 3 * 511
