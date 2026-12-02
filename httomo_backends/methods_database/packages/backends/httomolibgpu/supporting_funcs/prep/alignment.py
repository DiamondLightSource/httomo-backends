"""Memory support for projection distortion correction."""

import math

import numpy as np


def _calc_memory_bytes_distortion_correction_proj_discorpy(
    non_slice_dims_shape, dtype, **kwargs
):
    """Bound live arrays as input-stack bytes plus shared per-image workspace.

    Correction overwrites the input: uint16 stays uint16 and float32 stays
    float32. Coordinate construction uses up to float64 regardless of input
    dtype. Interpolation processes one image at a time; its previous result
    remains referenced while the next image is processed. Context, compilation
    and unused pool blocks are outside this estimate.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.uint16), np.dtype(np.float32)):
        raise ValueError("distortion correction requires uint16 or float32")
    height, width = (int(size) for size in non_slice_dims_shape)
    pixels = math.prod((height, width))
    coefficients = kwargs.get("list_fact")
    metadata_path = kwargs.get("metadata_path")
    if metadata_path is not None:
        # Match the method's file format and precedence over explicit factors.
        with open(metadata_path) as metadata:
            values = [float(line.split()[-1]) for line in metadata.read().splitlines()]
        if len(values) < 3:
            raise ValueError(
                "distortion metadata must include centers and coefficients"
            )
        coefficients = values[2:]
    if coefficients is None or len(coefficients) == 0:
        raise ValueError("distortion correction requires polynomial coefficients")
    order = kwargs.get("order", 3)
    if order not in range(6):
        raise ValueError("interpolation order must be between 0 and 5")

    # Two meshes and radius coexist with both the coefficient list's image
    # arrays and their stacked copy. Reduction happens after that list dies.
    polynomial = max(3 + 2 * len(coefficients), 4 + len(coefficients)) * 8 * pixels
    # Radius/map expressions can hold two extra float64 image temporaries.
    geometry = 56 * pixels
    # Four float64 planes, two float32 maps and the two-plane float32 index
    # array survive throughout interpolation. Current and previous results use
    # the original dtype. Integer input additionally converts to float32.
    interpolation = (48 + 2 * dtype.itemsize) * pixels
    if dtype == np.dtype(np.uint16):
        interpolation += 4 * pixels
    if order >= 2:
        padded_pixels = pixels
        if kwargs.get("mode", "constant") in ("nearest", "grid-constant"):
            padded_pixels = (height + 24) * (width + 24)
        # Bound padding, spline coefficients and a contiguous/filter copy.
        interpolation += 3 * 4 * padded_pixels
    else:
        interpolation += 4 * pixels  # possible contiguous image copy

    vectors = 8 * (height + width)
    # Each coefficient image can round separately before stacking; include
    # those allocations as well as small spline metadata and other arrays.
    rounding = (64 + 2 * len(coefficients)) * 511
    fixed = vectors + max(polynomial, geometry, interpolation) + rounding
    return int(pixels * dtype.itemsize), int(fixed)
