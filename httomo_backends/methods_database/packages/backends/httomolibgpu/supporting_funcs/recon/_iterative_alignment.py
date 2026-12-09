"""Coarse alignment memory planning; no CUDA imports or allocation probes."""

import math
from numbers import Integral

import numpy as np

# Approximate simultaneous float32 volume buffers for the inner solver.
# These are planning allowances, not implementation-specific allocation counts.
_SOLVER_VOLUMES = {
    "Landweber": 4,
    "SIRT": 6,
    "CGLS": 8,
    "FISTA": 12,
    "ADMM": 20,
    "OSEM": 8,
    "FBP": 4,
    "FBP3d_tomobar": 4,    
}


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def alignment_output_dims(non_slice_dims_shape, **kwargs):
    """Return the requested square reconstruction, excluding detector padding."""
    size = kwargs.get("recon_size")
    if size is None:
        size = non_slice_dims_shape[1]
    size = _positive_integer(size, "recon_size")
    return size, size


def estimate_alignment_memory(non_slice_dims_shape, dtype, **kwargs):
    """Return (bytes per detector row, fixed bytes) for module memory planning.

    Reserve the original input, float32 solver projections/volumes, alignment
    reprojections and registration scratch, and the returned reconstruction.
    Use larger volume allowances for more demanding solvers and regularisation,
    then add 50% headroom and 64 MiB of fixed workspace. Detector padding expands
    the working grid independently of the requested output crop.

    Iteration counts affect runtime, not this peak estimate. This deliberately
    coarse model does not profile CUDA/ASTRA allocations or include CUDA context,
    cached pool blocks or host-side shift/diagnostic histories. Actual usage can
    differ, particularly with unusual solver options or registration settings.
    """
    views, width = non_slice_dims_shape
    views = _positive_integer(views, "view count")
    width = _positive_integer(width, "detector width")
    method = kwargs.get("reconstruction_method", "SIRT")
    if method not in _SOLVER_VOLUMES:
        raise ValueError(f"Unsupported reconstruction_method: {method!r}")
    padding = kwargs.get("detector_pad", False)
    if padding is True:
        padding = math.ceil(1.5 * (math.sqrt(2) - 1) * width / 2)
    elif padding is False:
        padding = 0
    elif not isinstance(padding, Integral) or padding < 0:
        raise ValueError("detector_pad must be a boolean or a nonnegative integer")
    padding = int(padding)
    output = alignment_output_dims(non_slice_dims_shape, **kwargs)[0]
    padded_width = width + 2 * padding
    working = max(output, padded_width) if padding else output
    projection = views * padded_width * 4
    volume = working * working * 4
    returned = output * output * 4
    original = views * width * np.dtype(dtype).itemsize
    volumes = _SOLVER_VOLUMES[method]
    options = kwargs.get("solver_options") or {}
    if (
        kwargs.get("regularisation") is not None
        or options.get("regularisation") is not None
    ):
        volumes += 8
    # Full-sized projection allowances also cover subset solvers conservatively.
    solver = 4 * projection + volumes * volume
    alignment = 4 * projection + 3 * volume + 2 * returned
    per_row = math.ceil(1.5 * (original + solver + alignment))
    return per_row, 64 * 1024**2
