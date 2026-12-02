"""Memory accounting for integer rescaling."""

import math
import numpy as np

__all__ = ["_calc_memory_bytes_rescale_to_int"]


def _calc_memory_bytes_rescale_to_int(non_slice_dims_shape, dtype, **kwargs):
    """Bound input, optional nonfinite cleanup, range reductions and output.

    Supplied global statistics skip finite checking and cleanup. Otherwise
    reserve a float32 cleanup copy and a reduction packing copy even when
    actual input happens to be finite.
    Cleanup and integer output are separate stages, so take their maximum.
    """
    dtype = np.dtype(dtype)
    if dtype != np.dtype(np.float32):
        raise ValueError("rescale_to_int requires float32")
    bits = kwargs.get("bits", 8)
    if (
        isinstance(bits, (bool, np.bool_))
        or not isinstance(bits, (int, np.integer))
        or bits not in (8, 16, 32)
    ):
        raise ValueError("bits must be 8, 16 or 32")
    pixels = math.prod(int(size) for size in non_slice_dims_shape)
    output = pixels * (bits // 8)
    workspace = output
    if kwargs.get("glob_stats") is None:
        workspace = max(workspace, pixels * 8, pixels + 4 * math.ceil(pixels / 128))
    return int(pixels * 4 + workspace), 16 * 511
