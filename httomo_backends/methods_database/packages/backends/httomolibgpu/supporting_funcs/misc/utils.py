"""Memory accounting for the in-place data checker."""

import math
import numpy as np

__all__ = ["_calc_memory_bytes_data_checker"]


def _calc_memory_bytes_data_checker(non_slice_dims_shape, dtype, **kwargs):
    """Reserve strided-input packing, the int32 flag and allocation rounding."""
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("data_checker requires float32 or uint16")
    original = math.prod(int(size) for size in non_slice_dims_shape) * dtype.itemsize
    if not kwargs.get("infsnans_correct", True):
        return int(original), 511
    # The kernel writes a contiguous copy, then assigns it into the caller's
    # strided view. There is no independent output volume.
    return int(2 * original), 4 + 3 * 511
