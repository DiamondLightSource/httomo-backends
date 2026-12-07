#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Copyright 2022 Diamond Light Source Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ---------------------------------------------------------------------------
# Created By  : Tomography Team at DLS <scientificsoftware@diamond.ac.uk>
# Created Date: 21 September 2023
# ---------------------------------------------------------------------------
"""Modules for memory estimation for morph functions"""

import inspect
import math
from typing import Tuple
import numpy as np

from httomolibgpu.misc.morph import (
    data_resampler,
    sino_360_to_180,
    average_projection_frames,
)

__all__ = [
    "_calc_memory_bytes_data_resampler",
    "_calc_output_dim_data_resampler",
    "_calc_memory_bytes_sino_360_to_180",
    "_calc_output_dim_sino_360_to_180",
    "_calc_output_dim_average_projection_frames",
    "_calc_memory_bytes_average_projection_frames",
]


def _resampler_parameters(non_slice_dims_shape, **kwargs):
    shape = tuple(int(size) for size in non_slice_dims_shape)
    newshape = kwargs["newshape"]
    if len(newshape) != 2 or any(
        isinstance(size, (bool, np.bool_))
        or not isinstance(size, (int, np.integer))
        or size <= 0
        for size in newshape
    ):
        raise ValueError("newshape must contain two positive integer sizes")
    method = kwargs.get(
        "interpolation",
        inspect.signature(data_resampler).parameters["interpolation"].default,
    )
    if method not in ("nearest", "linear", "slinear", "cubic", "quintic", "pchip"):
        raise ValueError("unsupported interpolation method")
    degree = {"slinear": 1, "cubic": 3, "quintic": 5, "pchip": 3}.get(method)
    if degree is not None and min(shape) <= degree:
        raise ValueError(
            f"{method} requires at least {degree + 1} input points per axis"
        )
    return shape, tuple(int(size) for size in newshape), method, degree


def _calc_output_dim_data_resampler(non_slice_dims_shape, **kwargs):
    return _resampler_parameters(non_slice_dims_shape, **kwargs)[1]


def _averaging_factor(**kwargs):
    factor = kwargs.get(
        "projection_averaging_factor",
        inspect.signature(average_projection_frames)
        .parameters["projection_averaging_factor"]
        .default,
    )
    if (
        isinstance(factor, (bool, np.bool_))
        or not isinstance(factor, (int, np.integer))
        or factor < 1
    ):
        raise ValueError("projection_averaging_factor must be a positive integer")
    return int(factor)


def _calc_output_dim_average_projection_frames(non_slice_dims_shape, **kwargs):
    factor = _averaging_factor(**kwargs)
    angles, width = (int(size) for size in non_slice_dims_shape)
    return (angles + factor - 1) // factor, width


def _calc_memory_bytes_average_projection_frames(non_slice_dims_shape, dtype, **kwargs):
    """Reserve input/output and one angular group's promoted reduction buffers.

    The returned stack preserves input dtype. Integer means accumulate in
    float64; reserve conversion/packing of the grouped prefix and its mean
    result together. Remainder processing happens afterwards. Per-slice bytes
    refer to detector rows, so even a one-frame remainder scales with rows.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("average_projection_frames requires float32 or uint16")
    angles, width = (int(size) for size in non_slice_dims_shape)
    factor = _averaging_factor(**kwargs)
    original = angles * width * dtype.itemsize
    if factor == 1:
        return original, 511
    full, remainder = divmod(angles, factor)
    output = (full + bool(remainder)) * width * dtype.itemsize
    accumulator = 8 if dtype.kind == "u" else 4
    grouped = (full * factor + full) * width * accumulator if full else 0
    tail = (remainder + 1) * width * accumulator if remainder else 0
    return int(original + output + max(grouped, tail)), 16 * 511


def _calc_memory_bytes_data_resampler(non_slice_dims_shape, dtype, **kwargs):
    """Reserve stack input/float32 output plus shared interpolation workspace.

    non_slice_dims_shape describes the two resampled axes; slicing must follow
    the method's unchanged axis. CuPy RGI converts coordinates to float64 and
    integer values to float64. All six interpolation modes are supported.
    Sparse-spline solver internals use an explicit conservative allowance,
    not a profiled upper bound on cuSOLVER allocations. Context, compilation
    and unused memory-pool blocks are outside this array estimate.
    """
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("data_resampler requires float32 or uint16")
    shape, newshape, method, degree = _resampler_parameters(
        non_slice_dims_shape, **kwargs
    )
    height, width = shape
    pixels, samples = math.prod(shape), math.prod(newshape)
    per_slice = pixels * dtype.itemsize + samples * 4
    # Float32 source axes and float64 RGI copies/validation temporaries.
    axes = 32 * (height + width)
    # Values can be promoted or packed; the previous result survives during
    # the next interpn call. Each call makes float64 coordinates, masks,
    # int64 indices and distances. Linear additionally retains complements,
    # shifted indices, terms and old/new float64 accumulators.
    values = 8 * pixels
    if method == "nearest":
        scratch = 112 * samples
    elif method == "linear":
        scratch = 144 * samples
    elif method == "pchip":
        # The first pass interpolates the last input axis for every query,
        # retaining a (samples, height) float64 result. Hermite coefficients,
        # slopes, derivatives and their expression temporaries use float64.
        scratch = 144 * samples + 192 * pixels + 8 * samples * height + 256 * height
    else:
        entries = pixels * (degree + 1) ** 2
        # CSR data/indices, conversion/sorting copies, collocation intervals,
        # basis tables, coefficient/RHS copies and original grid coordinates.
        construction = 80 * entries + (64 + 32 * (degree + 1)) * pixels
        # QR factorisation is allocated internally by cuSOLVER, outside array
        # hooks. Keep a separate sparse-workspace allowance; fill-in depends
        # on the grid/backend, so this term remains a conservative heuristic.
        # The regular-grid matrix is banded before reordering. Allow for QR
        # fill beyond the original stencil as well as the original CSR work.
        bandwidth = degree * (width + 1)
        band_entries = pixels * min(pixels, 2 * bandwidth + 1)
        sparse_solver = max(64 * entries, 32 * band_entries)
        evaluation = (96 + 32 * (degree + 1)) * samples
        scratch = (
            max(construction + sparse_solver, evaluation) + 16 * pixels + 8 * samples
        )
    fixed = axes + values + scratch + 64 * 511
    return int(per_slice), int(fixed)


def _sino_overlap(width, **kwargs):
    """Match the library's nearest-integer, then next-even overlap rule."""
    default = inspect.signature(sino_360_to_180).parameters["overlap"].default
    overlap = kwargs.get("overlap", default)
    side = kwargs.get("side", default)
    if overlap is None:
        overlap = 0 
    if side is None:
        side = 'left'              
    if isinstance(overlap, (bool, np.bool_)) or not isinstance(
        overlap, (int, float, np.integer, np.floating)
    ):
        raise ValueError("overlap must be a finite real number")
    if not np.isfinite(overlap):
        raise ValueError("overlap must be a finite real number")
    overlap = int(np.round(overlap))
    if overlap % 2:
        overlap += 1
    if abs(overlap) >= width - 1:
        raise ValueError("Overlap must be less than size of the horizontal detector")
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    return overlap


def _calc_output_dim_sino_360_to_180(
    non_slice_dims_shape: Tuple[int, int],
    **kwargs,
) -> Tuple[int, int]:
    views, width = (int(size) for size in non_slice_dims_shape)
    overlap = _sino_overlap(width, **kwargs)
    # Positive overlaps are edge-padded back to twice the input width. Negative
    # overlaps create a gap and return early, keeping the wider stitched output.
    return views // 2, 2 * width - min(overlap, 0)


def _calc_memory_bytes_sino_360_to_180(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Bound signed-overlap stitching stages as per-slice bytes plus overhead.

    Both sides have the same allocation sizes. Reversed/sliced inputs are views
    and require no packed input copy. The caller's whole input remains live,
    including the last unused projection when its count is odd. Blending uses
    float32 even for uint16 input; returned output retains the input dtype.
    CUDA context, compilation and unused pool blocks are outside this model.
    """
    views, width = (int(size) for size in non_slice_dims_shape)
    overlap = _sino_overlap(width, **kwargs)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("sino_360_to_180 requires float32 or uint16")
    half_views = views // 2
    input_bytes = views * width * dtype.itemsize
    stitched = half_views * (2 * width - overlap) * dtype.itemsize
    weights = 0
    if overlap > 0:
        # Two weighted halves and their sum coexist during the assignment.
        # They are released before the final edge-padded output is allocated.
        blend = 3 * half_views * overlap * np.dtype(np.float32).itemsize
        padded = half_views * 2 * width * dtype.itemsize
        # Edge assignment aliases the padded array, so CuPy copies one boundary
        # plane (half_views by detector rows) before broadcasting it into place.
        edge_copy = half_views * dtype.itemsize
        per_slice = input_bytes + stitched + max(blend, padded + edge_copy)
        # linspace first constructs float64 values, then converts to float32.
        # Reserving both vectors also bounds the weights retained during padding.
        weights = overlap * (
            np.dtype(np.float64).itemsize + np.dtype(np.float32).itemsize
        )
    elif overlap < 0:
        # One half is edge-padded into the gap before assignment to the wider
        # stitched output. This branch returns without final symmetric padding.
        padded_half = half_views * (width + abs(overlap)) * dtype.itemsize
        edge_copy = half_views * dtype.itemsize
        per_slice = input_bytes + stitched + padded_half + edge_copy
    else:
        per_slice = input_bytes + stitched
    # Eight allocations bound all live array rounding and small scalar buffers.
    return int(per_slice), int(weights + 8 * 511)
