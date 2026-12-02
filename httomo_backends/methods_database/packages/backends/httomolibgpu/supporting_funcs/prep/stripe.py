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
"""Modules for memory estimation for stripe removal methods"""

import inspect
import math
from functools import lru_cache
from typing import Tuple
import numpy as np

from httomo_backends.cufft import CufftType, cufft_estimate_1d
from httomolibgpu import cupywrapper
from httomolibgpu.prep.stripe import (
    raven_filter,
    remove_stripe_fw,
    remove_stripe_based_sorting,
    remove_all_stripe,
)
from httomo_backends.methods_database.packages.backends.httomolibgpu.supporting_funcs.misc.corr import (
    _median_local_memory_reserve,
)

__all__ = [
    "_calc_memory_bytes_for_slices_remove_stripe_fw",
    "_calc_memory_bytes_remove_stripe_ti",
    "_calc_memory_bytes_remove_stripe_based_sorting",
    "_calc_memory_bytes_remove_all_stripe",
    "_calc_memory_bytes_raven_filter",
]


@lru_cache(maxsize=128)
def _sorting_device_median_workspace(device_id, dtype_name, size, dim):
    """Reserve the full median window per resident thread, not per voxel.

    CuPy's ndimage median uses generated ElementwiseKernel specializations,
    without a public compiled local-size query. Avoid depending on private
    kernel caches: charge the full window even where registers/partial selection
    reduce its actual footprint. This remains a conservative driver heuristic.
    """
    if size == 1:
        return 0  # Single-element rank filtering uses no selection array.
    cp = cupywrapper.cp
    with cp.cuda.Device(device_id):
        properties = cp.cuda.runtime.getDeviceProperties(device_id)
        window_bytes = size**dim * np.dtype(dtype_name).itemsize
        return _median_local_memory_reserve(
            window_bytes,
            properties["multiProcessorCount"],
            properties["maxThreadsPerMultiProcessor"],
        )


def _sorting_median_local_workspace(dtype, size, dim):
    cupywrapper.require_gpu("sorting stripe memory estimation")
    device_id = cupywrapper.cp.cuda.runtime.getDevice()
    return _sorting_device_median_workspace(device_id, dtype.name, size, dim)


def _sorting_workspace(non_slice_dims_shape, dtype, *, size, dim):
    """Bound _rs_sort scratch, excluding the caller's input sinogram/slab.

    Used by standalone sorting removal and the stages of remove_all_stripe.
    Sort-backend temporary sizing is implementation dependent; reserve packed
    keys and extra int64 index buffers rather than assuming indices use the
    input dtype. Native median windows are (1, size) or (size, size).
    """
    angles, width = (int(value) for value in non_slice_dims_shape)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("sorting stripe removal requires float32 or uint16")
    if (
        isinstance(size, (bool, np.bool_))
        or not isinstance(size, (int, np.integer))
        or size < 1
    ):
        raise ValueError("size must be a positive integer")
    if isinstance(dim, (bool, np.bool_)) or dim not in (1, 2):
        raise ValueError("dim must be 1 or 2")
    pixels = angles * width
    values = pixels * dtype.itemsize
    indices = pixels * np.dtype(np.int64).itemsize
    # Sorting may pack keys and keep index/key work areas while constructing
    # the permutation. Include two retained index planes and a conservative
    # four-index/two-key backend allowance. Subsequent stages keep both indices,
    # the sorted values and their median-filtered/corrected versions.
    sorting = 2 * indices + 4 * indices + 2 * values
    filtering_and_unsorting = 2 * indices + 3 * values
    coordinates = (angles + width) * np.dtype(np.int64).itemsize
    footprint = int(size) ** int(dim) * np.dtype(np.bool_).itemsize
    local = _sorting_median_local_workspace(dtype, int(size), int(dim))
    return int(
        max(sorting, filtering_and_unsorting)
        + coordinates
        + footprint
        + local
        + 32 * 511
    )


def _calc_memory_bytes_remove_stripe_based_sorting(
    non_slice_dims_shape, dtype, **kwargs
):
    """Reserve one in-place input slab plus reusable one-sinogram scratch.

    Input strides do not require a second whole slab; _rs_sort's packing and
    sorting copies belong to its single-sinogram workspace. CUDA context,
    compilation, other kernels' retained backing and unused pool blocks are
    outside this estimate. Device local backing may already be reserved.
    """
    dtype = np.dtype(dtype)
    default = inspect.signature(remove_stripe_based_sorting).parameters["size"].default
    size = kwargs.get("size", default)
    width = int(non_slice_dims_shape[1])
    if size is None:
        size = 21 if width > 2000 else max(5, int(0.01 * width))
    scratch = _sorting_workspace(
        non_slice_dims_shape, dtype, size=size, dim=kwargs.get("dim", 1)
    )
    return (
        math.prod(int(value) for value in non_slice_dims_shape) * dtype.itemsize,
        scratch,
    )


def _calc_memory_bytes_remove_stripe_ti(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Bound TI's live arrays and cached FFT workspaces.

    Odd detector widths allocate an even-width slab; the unpadded return value
    is a view retaining that whole allocation. Means use float32 for float32
    input and float64 for uint16. Gamma is float64, so the spectral product is
    complex128 and the inverse is float64 before conversion to the input dtype.
    FFT workspace uses the largest per-row estimate from batches 1 and 200;
    this is a conservative approximation to cuFFT's batch-dependent planning.
    Context, compilation and unused memory-pool blocks are outside this model.
    """
    angles, width = (int(size) for size in non_slice_dims_shape)
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float32), np.dtype(np.uint16)):
        raise ValueError("remove_stripe_ti requires float32 or uint16")
    fft_width = width + width % 2
    input_bytes = angles * width * dtype.itemsize
    padded_input = angles * fft_width * dtype.itemsize if width % 2 else 0
    # CuPy's edge assignment aliases its padded output and copies one boundary
    # plane before broadcasting it; this scales with angles and detector rows.
    padding_edge = angles * dtype.itemsize if width % 2 else 0
    mean_dtype = np.dtype(np.float32 if dtype == np.dtype(np.float32) else np.float64)
    mean = fft_width * mean_dtype.itemsize
    spectrum = (fft_width // 2 + 1) * (2 * mean_dtype.itemsize)
    product = (fft_width // 2 + 1) * np.dtype(np.complex128).itemsize
    inverse = fft_width * np.dtype(np.float64).itemsize
    converted = fft_width * dtype.itemsize

    forward_kind = (
        CufftType.CUFFT_R2C
        if mean_dtype == np.dtype(np.float32)
        else CufftType.CUFFT_D2Z
    )
    workspace = sum(
        max(
            math.ceil(
                cufft_estimate_1d(nx=fft_width, fft_type=kind, batch=batch) / batch
            )
            for batch in (1, 200)
        )
        for kind in (forward_kind, CufftType.CUFFT_Z2D)
    )
    gamma_workspace = cufft_estimate_1d(
        nx=fft_width, fft_type=CufftType.CUFFT_D2Z, batch=1
    )
    per_slice = (
        input_bytes
        + padded_input
        + workspace
        + max(
            padding_edge,
            2 * mean,
            mean + mean + spectrum,
            mean + spectrum + product,
            mean + 2 * product + inverse,
            mean + inverse + converted,
        )
    )
    # Gamma construction holds float64 frequency/absolute/power intermediates.
    # Later gamma and its one-dimensional FFT coexist with batched processing.
    gamma_real = fft_width * np.dtype(np.float64).itemsize
    gamma_spectrum = (fft_width // 2 + 1) * np.dtype(np.complex128).itemsize
    fixed = (
        max(4 * gamma_real, gamma_real + gamma_spectrum) + gamma_workspace + 32 * 511
    )
    return int(per_slice), int(fixed)


def _calc_memory_bytes_for_slices_remove_stripe_fw(
    dims_shape: Tuple[int, int, int],
    dtype: np.dtype,
    **kwargs,
) -> int:
    return remove_stripe_fw(dims_shape, calc_peak_gpu_mem=True, **kwargs)


def _calc_memory_bytes_remove_all_stripe(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:
    """Reserve one in-place slab plus peak single-sinogram pipeline scratch.

    Reuse _rs_sort's workspace for large-stripe and final sorting stages, adding
    the arrays retained by their callers. Detection/interpolation includes
    float64 column arithmetic even though this method accepts float32 only.
    Sort-backend and device-local allowances remain conservative heuristics;
    CUDA context, compilation, other retained backing and unused pool blocks
    are outside this estimate.
    """
    dtype = np.dtype(dtype)
    if dtype != np.dtype(np.float32):
        raise ValueError("remove_all_stripe requires float32")
    angles, width = (int(value) for value in non_slice_dims_shape)
    defaults = inspect.signature(remove_all_stripe).parameters
    large_size = kwargs.get("la_size", defaults["la_size"].default)
    small_size = kwargs.get("sm_size", defaults["sm_size"].default)
    dim = kwargs.get("dim", defaults["dim"].default)
    normalize = kwargs.get("normalize", defaults["normalize"].default)
    sinogram = angles * width * dtype.itemsize
    large_sorting = _sorting_workspace(
        non_slice_dims_shape, dtype, size=large_size, dim=1
    )
    final_sorting = _sorting_workspace(
        non_slice_dims_shape, dtype, size=small_size, dim=dim
    )
    # _rs_dead keeps a mutable copy and smoothed data. Missing-column gathers,
    # differences, float64 weighted interpolation and its sum coexist; charge
    # all columns as missing rather than guessing which data will trigger it.
    large_local = _sorting_median_local_workspace(dtype, int(large_size), 1)
    uniform_local = _sorting_median_local_workspace(dtype, 10, 1)
    dead_stripes = 7 * sinogram + max(large_local, uniform_local)
    # With normalization, the new argsort runs while the caller's original
    # sinogram, normalized copy, old permutations (two int64 planes), sorted/
    # smoothed data and tiled factors still live. Without it only the caller's
    # sinogram is added to the shared conservative sorting-stage bound.
    large_stripes = large_sorting + (9 if normalize else 1) * sinogram
    sorting = final_sorting + sinogram
    # nan_to_num copies the sorted result and uses finite-value boolean masks.
    cleanup = 4 * sinogram
    # Column detection retains sort/fit vectors, masks, anchors, missing-column
    # indices, search results and float64 weights. Vectors are not slab-sized.
    vectors = (
        32 * width * np.dtype(np.float64).itemsize
        + angles * np.dtype(np.int64).itemsize
    )
    fixed = max(dead_stripes, large_stripes, sorting, cleanup) + vectors + 64 * 511
    return int(sinogram), int(fixed)


def _calc_memory_bytes_raven_filter(
    non_slice_dims_shape: Tuple[int, int],
    dtype: np.dtype,
    **kwargs,
) -> Tuple[int, int]:

    if "pad_x" not in kwargs:
        params = inspect.signature(raven_filter).parameters
        kwargs["pad_x"] = params["pad_x"].default
    pad_x = kwargs["pad_x"]

    if "pad_y" not in kwargs:
        params = inspect.signature(raven_filter).parameters
        kwargs["pad_y"] = params["pad_y"].default
    pad_y = kwargs["pad_y"]

    # Unpadded input
    input_size = np.prod(non_slice_dims_shape) * dtype.itemsize

    # Padded input
    padded_non_slice_dims_shape = (
        non_slice_dims_shape[0] + 2 * pad_y,
        non_slice_dims_shape[1] + 2 * pad_x,
    )
    in_slice_size_pad = (
        (padded_non_slice_dims_shape[0])
        * (padded_non_slice_dims_shape[1])
        * dtype.itemsize
    )

    # Conversion of padded input data to `complex64` (implicitly done by `fft2()` function)
    complex_slice_fft_data = in_slice_size_pad / dtype.itemsize * np.complex64().nbytes

    # 2D FFT becomes two 1D FFTs (possibly due to applying 2D FFT to non-adjacent axes 0 and
    # 2), so a plan for a 1D FFT is needed rather than a plan for a 2D FFT
    fft_1d_plan = cufft_estimate_1d(
        nx=padded_non_slice_dims_shape[0],
        fft_type=CufftType.CUFFT_C2C,
        batch=non_slice_dims_shape[1],
    )

    # Copy from applying fftshift to FFT result
    complex_slice_fft_data_shifted = complex_slice_fft_data

    # Two copies of `complex64` data come from 2D IFFT becoming a loop over two 1D IFFTs, and
    # applying 1D IFFT to non-adjacent axes 0 and 2 causes data to not be C contiguous (thus,
    # needing to be copied to get a version of the data which is C contiguous)
    #
    # NOTE: The same copies are generated by the 2D FFT becoming two 1D FFTs, but the order of
    # allocations and deallocations of those copies are such that they don't contribute to peak
    # GPU memory usage. Thus, they aren't accounted for in the estimated memory, unlike the
    # copies generated by the 2D IFFT becoming two 1D IFFTs
    ifft_complex64_copies = 2 * complex_slice_fft_data

    tot_memory_bytes = int(
        input_size
        + in_slice_size_pad
        + complex_slice_fft_data
        + 2 * fft_1d_plan
        + complex_slice_fft_data_shifted
        + ifft_complex64_copies
    )

    return (tot_memory_bytes, 0)
